"""H3a: frozen lead-II LUDB source cache and manual landmark audit, no training.

PhysioNet LUDB 1.0.1 DOI 10.13026/eegm-h675, ODC Attribution 1.0.
200 subjects, one ten-second recording each; channel-specific manual annotation
extension .ii. Do not download/save demographics or diagnostic labels intentionally.
"""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import numpy as np

from ecg_core.data.butqdb import hash_file, write_json, retry
from ecg_core.data.contracts import to_mv

WAVES={"p":"P","N":"QRS","t":"T"}
SPLITS=("train","validation","test")


def split_records(ids, salt, counts):
    if len(ids)!=len(set(ids)) or sum(counts.values())!=len(ids) or set(counts)!=set(SPLITS):
        raise ValueError("Invalid record split")
    order=sorted(ids,key=lambda r:(hashlib.sha256(f"{salt}:{r}".encode()).hexdigest(),r))
    result={};i=0
    for s in SPLITS:
        for rid in order[i:i+counts[s]]:result[rid]=s
        i+=counts[s]
    return result


def parse_triplets(samples,symbols,length):
    """Only immediate ordered ( p/N/t ) triples are accepted; retain every raw marker.

    No imputation, no inferred missing waves, no automatic labels/background masks.
    Offset is preserved as a source point; evidence span is [onset, offset+1).
    """
    x=list(samples); y=list(symbols)
    if (len(x)!=len(y) or any(type(p) not in (int,np.int64,np.int32) for p in x)
            or x!=sorted(x) or any(not 0<=p<length for p in x)):
        raise ValueError("Malformed source annotation coordinates")
    raw=[dict(source_sample=int(p),symbol=str(s)) for p,s in zip(x,y)]
    triplets=[];unparsed=[];i=0
    while i<len(x):
        if (i+2<len(x) and y[i]=="(" and y[i+1] in WAVES and y[i+2]==")"
                and x[i]<=x[i+1]<=x[i+2] and x[i]<x[i+2]):
            triplets.append(dict(wave=WAVES[y[i+1]],onset_sample=int(x[i]),peak_sample=int(x[i+1]),
                offset_sample=int(x[i+2]),end_sample_exclusive=int(x[i+2])+1,raw_indices=[i,i+1,i+2]))
            i+=3
        else:
            unparsed.append(i);i+=1
    if len(raw)!=3*len(triplets)+len(unparsed):
        raise ValueError("Annotation conservation failure")
    return raw,triplets,unparsed


def read_record(rid,cfg,wfdb):
    pn=cfg["pn_dir"]
    h=retry(lambda:wfdb.rdheader(rid,pn_dir=pn))
    leads=[str(x).strip().lower() for x in h.sig_name]
    if leads.count(cfg["lead"])!=1 or h.fs!=cfg["source_fs_hz"] or h.sig_len!=cfg["source_samples"]:
        raise ValueError(f"Unexpected lead/rate/length: {rid}")
    index=leads.index(cfg["lead"])
    rec=retry(lambda:wfdb.rdrecord(rid,pn_dir=pn,channels=[index],physical=True,
        sampfrom=0,sampto=cfg["source_samples"]))
    ann=retry(lambda:wfdb.rdann(rid,cfg["annotation_extension"],pn_dir=pn))
    if str(rec.sig_name[0]).strip().lower()!=cfg["lead"] or rec.fs!=cfg["source_fs_hz"]:
        raise ValueError("Lead metadata changed")
    signal=to_mv(rec.p_signal[:,0],rec.units[0]).astype("<f4")
    if signal.shape!=(cfg["source_samples"],) or not np.isfinite(signal).all():
        raise ValueError(f"Malformed/missing waveform: {rid}")
    raw,waves,unparsed=parse_triplets([int(x) for x in ann.sample],ann.symbol,len(signal))
    metadata=dict(record_id=rid,record_group=f"ludb:{rid}",source_fs_hz=int(rec.fs),
        source_lead=str(rec.sig_name[0]),source_unit=str(rec.units[0]),unit="mV",start_sample=0,
        end_sample=len(signal),source_channel_index=index,annotation_extension=cfg["annotation_extension"],
        raw_annotations=raw,waves=waves,unparsed_indices=unparsed,
        annotation_status="complete_triplets" if raw and waves and not unparsed else "requires_review",
        signal_sha256=hashlib.sha256(signal.tobytes()).hexdigest(),
        annotations_sha256=hashlib.sha256(json.dumps(raw,sort_keys=True,separators=(",",":")).encode()).hexdigest())
    return signal,metadata


def prepare(cfg,out,commit,wfdb_module=None):
    if wfdb_module is None:
        import wfdb as wfdb_module
    if (cfg["dataset"],cfg["version"],cfg["pn_dir"],cfg["lead"],cfg["annotation_extension"],
        cfg["source_fs_hz"],cfg["source_samples"])!=("ludb","1.0.1","ludb/1.0.1/data","ii","ii",500,5000):
        raise ValueError("Unexpected source configuration")
    ids=[str(i) for i in range(cfg["record_ids"]["start"],cfg["record_ids"]["end_inclusive"]+1)]
    if ids!=[str(i) for i in range(1,201)]:raise ValueError("Audit requires fixed full LUDB record list")
    membership=split_records(ids,cfg["split_salt"],cfg["split_counts"])
    out=Path(out)
    if out.exists():raise FileExistsError("Refuse to overwrite prior run")
    out.mkdir(parents=True)
    identity=dict(config=cfg,git_commit=commit,versions=dict(python=platform.python_version(),numpy=np.__version__,
        wfdb=getattr(wfdb_module,"__version__","unknown")),auto_confirm_allowed=False)
    state=dict(identity=identity,status="running",started_utc=datetime.now(timezone.utc).isoformat())
    write_json(out/"run_manifest.json",state)
    try:
        records=[];signals=[];seen={}
        split_summary={s:dict(records=0,complete_triplet_records=0,unparsed_markers=0,raw_markers=0,
            wave_counts={k:0 for k in WAVES.values()}) for s in SPLITS}
        for rid in ids:
            sig,r=read_record(rid,cfg,wfdb_module)
            s=membership[rid];r["split"]=s;r["row_index"]=len(records)
            # Exact duplicate sources are a hard audit failure across any group.
            if r["signal_sha256"] in seen:
                raise ValueError(f"Duplicate waveform source in distinct records: {seen[r['signal_sha256']]} and {rid}")
            seen[r["signal_sha256"]]=rid
            signals.append(sig);records.append(r)
            summary=split_summary[s]
            summary["records"]+=1
            summary["complete_triplet_records"]+=int(r["annotation_status"]=="complete_triplets")
            summary["unparsed_markers"]+=len(r["unparsed_indices"]);summary["raw_markers"]+=len(r["raw_annotations"])
            for w in r["waves"]:summary["wave_counts"][w["wave"]]+=1
            if len(records)%10==0:print(f"H3 data audit: {len(records)}/200",flush=True)
        if any(split_summary[s]["records"]!=cfg["split_counts"][s] for s in SPLITS):
            raise ValueError("Split accounting mismatch")
        cache=out/"lead_ii_signals.npz";np.savez_compressed(cache,signals=np.stack(signals),
            record_ids=np.asarray(ids,dtype="U3"))
        with np.load(cache,allow_pickle=False) as z:
            if z["signals"].shape!=(200,5000) or z["record_ids"].tolist()!=ids:
                raise ValueError("Cache readback mismatch")
            if any(hashlib.sha256(z["signals"][i].astype("<f4").tobytes()).hexdigest()!=r["signal_sha256"] for i,r in enumerate(records)):
                raise ValueError("Signal hash readback mismatch")
        manifest=dict(schema_version=cfg["schema_version"],dataset="ludb",version="1.0.1",source_doi="10.13026/eegm-h675",
            source_url="https://physionet.org/content/ludb/1.0.1/",license="ODC Attribution v1.0",
            split_unit="one source recording per reported subject; no source diagnosis or demographics persisted",
            split_sha256=hashlib.sha256(json.dumps(membership,sort_keys=True).encode()).hexdigest(),
            signal_cache_sha256=hash_file(cache),records=records,reference_scope="manual markers only; no absent-wave negatives",
            requires_review=True,auto_confirm_allowed=False)
        write_json(out/"dataset_manifest.json",manifest)
        metrics=dict(status="complete",identity=identity,split_summary=split_summary,
             artifact_sha256={f:hash_file(out/f) for f in ("lead_ii_signals.npz","dataset_manifest.json")},
             limitations=["Source lead II static 10s, not Holter/wearable validation", "Unparsed/missing waves remain unknown",
                 "No model trained; no clinical intervals or diagnoses", "Training labels and eligibility will be finalized after audit"])
        write_json(out/"metrics.json",metrics)
        state.update(status="complete",completed_utc=datetime.now(timezone.utc).isoformat(),metrics_sha256=hash_file(out/"metrics.json"))
        write_json(out/"run_manifest.json",state)
        print("H3_DATA_READY_FOR_REVIEW",out,flush=True)
        return metrics
    except Exception as exc:
        state.update(status="failed",error=f"{type(exc).__name__}: {exc}");write_json(out/"run_manifest.json",state);raise


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--config",required=True);p.add_argument("--run-dir",required=True)
    a=p.parse_args();cfg=json.loads(Path(a.config).read_text(encoding="utf-8"))
    commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    prepare(cfg,a.run_dir,commit)


if __name__=="__main__":main()
