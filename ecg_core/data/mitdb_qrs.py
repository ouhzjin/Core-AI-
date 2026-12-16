"""Bounded MIT-BIH reference QRS source, patient-isolated cache.

No H1 prediction is used to exclude difficult ECG. Source position is canonical.
Explicit non-QRS markers are not treated as reference beats; unknown/ambiguous
annotations have a local exclusion mask rather than being labelled negative.
"""
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import json

import numpy as np
from scipy.signal import resample_poly

from .contracts import to_mv
from .labels import BEAT_CLASSES, map_mitdb_symbol, mitdb_patient_group
from .butqdb import hash_file, retry, write_json

RECORDS = tuple("100 101 102 103 104 105 106 107 108 109 111 112 113 114 115 116 117 118 119 121 122 123 124 200 201 202 203 205 207 208 209 210 212 213 214 215 217 219 220 221 222 223 228 230 231 232 233 234".split())
SOURCE_FS, WORK_FS = 360, 250
SPLITS = ("train", "validation", "test")
SMOKE = {"100","105","119","200"}
NONBEAT = {"+", "~", "x", '"'}
URL = "https://physionet.org/content/mitdb/1.0.0/"


def group(record_id):
    if record_id not in RECORDS:
        raise ValueError("Unknown MIT-BIH v1.0.0 recording")
    return mitdb_patient_group(record_id).split(":")[1]


def split_digest(cfg):
    return sha256(json.dumps(cfg["subject_split"],sort_keys=True,separators=(",",":")).encode()).hexdigest()


def validate_config(cfg):
    if (cfg["purpose"],cfg["dataset"],cfg["version"]) != ("h2_qrs_research_pilot","mitdb","1.0.0"):
        raise ValueError("Wrong research dataset")
    if cfg["excluded_records"] != ["207"] or cfg["seconds_per_record"] != 300 or cfg["lead_index"] != 0:
        raise ValueError("Pilot fixed to first 300 seconds, first lead, record 207 excluded")
    if (cfg["source_sampling_rate_hz"],cfg["work_sampling_rate_hz"],cfg["window_seconds"],cfg["stride_seconds"]) != (360,250,16,8):
        raise ValueError("Unexpected timebase or windowing")
    if cfg["tolerances_ms"] != [50,150] or cfg["validation_selection_tolerance_ms"] != 50:
        raise ValueError("Pilot scoring protocol changed")
    if cfg["target_radius_ms"] != 20 or cfg["edge_exclusion_ms"] != 500 or cfg["ambiguous_annotation_exclusion_ms"] != 300:
        raise ValueError("Pilot label/mask protocol changed")
    if cfg["refractory_ms"] != 200 or cfg["threshold_grid"] != [0.3,0.4,0.5,0.6,0.7]:
        raise ValueError("Pilot decoder protocol changed")
    mapping={}
    if set(cfg["subject_split"]) != set(SPLITS):
        raise ValueError("Split names mismatch")
    for split in SPLITS:
        if not cfg["subject_split"][split]:
            raise ValueError("Empty split")
        for patient in cfg["subject_split"][split]:
            if patient in mapping:
                raise ValueError("Duplicate subject across splits")
            mapping[patient]=split
    if set(mapping) != {group(r) for r in RECORDS if r not in cfg["excluded_records"]}:
        raise ValueError("Incomplete patient inventory")
    if any(mapping[group(r)] != "train" for r in SMOKE):
        raise ValueError("Exposed M0 pilot records must stay in training")
    return mapping


def source_to_work(indices):
    i=np.asarray(indices,dtype=np.int64)
    return (2*i*WORK_FS+SOURCE_FS)//(2*SOURCE_FS)


def work_to_source(indices):
    i=np.asarray(indices,dtype=np.int64)
    return (2*i*SOURCE_FS+WORK_FS)//(2*WORK_FS)


def build_reference(samples, symbols, length, cfg, aux_notes=None):
    """Return canonical beat indices/labels, source mask and exclusion counts."""
    samples=np.asarray(samples,dtype=np.int64)
    if len(samples)!=len(symbols) or np.any(np.diff(samples)<0):
        raise ValueError("Unsorted or inconsistent annotations")
    if aux_notes is None:
        aux_notes=[""]*len(samples)
    if len(aux_notes)!=len(samples):
        raise ValueError("Missing annotation metadata")
    valid=np.ones(length,dtype=bool)
    margin=round(SOURCE_FS*cfg["ambiguous_annotation_exclusion_ms"]/1000)
    edge=round(SOURCE_FS*cfg["edge_exclusion_ms"]/1000)
    valid[:edge]=False
    valid[-edge:]=False
    beats, labels=[],[]
    uncertain=Counter()
    flutter_start=None
    def local_mask(s):
        valid[max(0,s-margin):min(length,s+margin+1)]=False
    for s,symbol,note in zip(samples,symbols,aux_notes):
        s=int(s)
        if not 0<=s<length:
            continue
        label=map_mitdb_symbol(symbol)
        if label is not None:
            beats.append(s);labels.append(label)
        elif symbol=="[":
            if flutter_start is None:
                flutter_start=max(0,s-margin)
            uncertain["flutter_start"]+=1
        elif symbol=="]":
            if flutter_start is not None:
                valid[flutter_start:min(length,s+margin+1)]=False
                flutter_start=None
            else:
                valid[:min(length,s+margin+1)]=False
            uncertain["flutter_end"]+=1
        elif symbol=="!":
            # If the interval's start is absent, conservative local ambiguity.
            local_mask(s);uncertain["flutter_wave"]+=1
        elif symbol not in NONBEAT:
            # Isolated QRS-like artifacts and any unsupported/unknown types.
            local_mask(s);uncertain[symbol]+=1
        elif any(tag in (note or "").upper() for tag in ("MISSB","TAPE SLIP")):
            local_mask(s);uncertain["uncertain_comment"]+=1
    if flutter_start is not None:
        valid[flutter_start:]=False
    ref=np.asarray(beats,dtype=np.int64)
    if len(ref) and np.any(np.diff(ref)<=0):
        raise ValueError("Duplicate or unsorted reference QRS")
    return ref,np.asarray(labels,dtype="U1"),valid,dict(uncertain)


def make_work(raw, ref, valid, cfg):
    if raw.ndim!=1 or not np.isfinite(raw).all() or len(raw)!=len(valid):
        raise ValueError("Non-finite, non-contiguous or invalid source signal")
    working=resample_poly(raw,25,36).astype(np.float32)
    wc=np.minimum(work_to_source(np.arange(len(working))),len(raw)-1)
    work_valid=valid[wc]
    target=np.zeros(len(working),dtype=np.uint8)
    radius=round(WORK_FS*cfg["target_radius_ms"]/1000)
    for p in source_to_work(ref):
        target[max(0,p-radius):min(len(target),p+radius+1)]=1
    # An excluded label cannot contribute to positive/negative loss.
    target[~work_valid]=0
    if not np.isfinite(working).all():
        raise ValueError("Nonfinite resampled signal")
    return working,target,work_valid


def read_source(record_id,cfg):
    import wfdb
    if record_id not in RECORDS or record_id in cfg["excluded_records"]:
        raise ValueError("Unexpected record for this pilot")
    header=retry(lambda:wfdb.rdheader(record_id,pn_dir="mitdb/1.0.0"))
    stop=cfg["seconds_per_record"]*SOURCE_FS
    if header.fs!=SOURCE_FS or header.sig_len<stop or header.n_sig<1:
        raise ValueError("Unexpected native recording metadata")
    record=retry(lambda:wfdb.rdrecord(record_id,pn_dir="mitdb/1.0.0",sampfrom=0,sampto=stop,channels=[0],physical=True))
    ann=retry(lambda:wfdb.rdann(record_id,"atr",pn_dir="mitdb/1.0.0",sampfrom=0,sampto=stop,shift_samps=False))
    raw=to_mv(record.p_signal[:,0],record.units[0]).astype(np.float32)
    if len(raw)!=stop or record.fs!=SOURCE_FS:
        raise ValueError("Source range or sample rate mismatch")
    notes=ann.aux_note if ann.aux_note is not None else [""]*len(ann.sample)
    ref,labels,valid,uncertain=build_reference(ann.sample,ann.symbol,len(raw),cfg,notes)
    work,target,work_valid=make_work(raw,ref,valid,cfg)
    provenance=sha256(json.dumps({"samples":[int(x) for x in ann.sample],"symbols":list(ann.symbol),
                                  "aux_note":list(notes)},ensure_ascii=False,sort_keys=True).encode()).hexdigest()
    if not valid[ref].any():
        raise ValueError("No scored reference QRS")
    meta={"record_id":record_id,"patient_group":mitdb_patient_group(record_id),"lead":record.sig_name[0],
          "source_unit":record.units[0],"work_unit":"mV","source_fs_hz":SOURCE_FS,"source_start":0,"source_end_exclusive":stop,
          "source_annotation_digest":provenance,"annotation_digest_scope":"parsed samples, symbols, aux_note",
          "work_fs_hz":WORK_FS,"work_samples":len(work),"reference_beats":len(ref),
          "scored_reference_beats":int(valid[ref].sum()),"unscored_seconds":float((~valid).sum()/SOURCE_FS),
          "reference_label_counts":dict(Counter(labels.tolist())),"ambiguous_annotations":uncertain}
    arrays={"raw":raw,"work":work,"ref":ref,"labels":labels,"valid":valid,"target":target,"work_valid":work_valid}
    return arrays,meta


def summarize_inventory(rows):
    return {s:{"records":sum(r["split"]==s for r in rows),"subjects":sorted({r["patient_group"] for r in rows if r["split"]==s}),
               "seconds":sum((r["source_end_exclusive"]-r["source_start"])/SOURCE_FS for r in rows if r["split"]==s),
               "unscored_seconds":sum(r["unscored_seconds"] for r in rows if r["split"]==s),
               "reference_beats":sum(r["reference_beats"] for r in rows if r["split"]==s),
               "scored_reference_beats":sum(r["scored_reference_beats"] for r in rows if r["split"]==s)} for s in SPLITS}


def prepare_dataset(cfg,out,commit,versions):
    mapping=validate_config(cfg);out=Path(out);out.mkdir(parents=True,exist_ok=False)
    inventory=[];payload={}
    try:
        for rid in RECORDS:
            if rid in cfg["excluded_records"]:
                continue
            arrays,row=read_source(rid,cfg);row["split"]=mapping[group(rid)]
            inventory.append(row)
            payload.update({rid+"_"+k:v for k,v in arrays.items()})
            print(rid,row["split"],row["lead"],"ref",row["reference_beats"],"scored",row["scored_reference_beats"],flush=True)
        data=out/"records.npz";np.savez_compressed(data,**payload)
        manifest={"status":"passed","purpose":cfg["purpose"],"dataset_url":URL,"citation_doi":"10.13026/C2F305",
                  "license":"ODC Attribution v1.0","created_utc":datetime.now(timezone.utc).isoformat(),"git_commit":commit,
                  "packages":versions,"config":cfg,"label_version":"mitdb_qrs_reference_v1","split_sha256":split_digest(cfg),
                  "data_sha256":hash_file(data),"records":inventory,"summary":summarize_inventory(inventory),
                  "warning":"Selected first 300 s, patient-held-out research pilot, record 207 excluded. Not a clinical validation."}
        write_json(out/"manifest.json",manifest)
        return manifest
    except Exception as exc:
        write_json(out/"prepare_failed.json",{"status":"failed","processed":inventory,"error":f"{type(exc).__name__}: {exc}"})
        raise


def load_dataset(path):
    path=Path(path);m=json.loads((path/"manifest.json").read_text(encoding="utf-8"))
    cfg=m["config"];mapping=validate_config(cfg)
    if m["status"]!="passed" or m["label_version"]!="mitdb_qrs_reference_v1" or m["split_sha256"]!=split_digest(cfg):
        raise ValueError("Invalid dataset manifest")
    if hash_file(path/"records.npz")!=m["data_sha256"]:
        raise ValueError("Data hash mismatch")
    records={};expected={r for r in RECORDS if r not in cfg["excluded_records"]}
    if len(m["records"])!=len(expected) or {r["record_id"] for r in m["records"]}!=expected:
        raise ValueError("Incomplete or duplicate record inventory")
    with np.load(path/"records.npz",allow_pickle=False) as f:
        for row in m["records"]:
            rid=row["record_id"]
            if row["split"]!=mapping[group(rid)] or row["patient_group"]!=mitdb_patient_group(rid):
                raise ValueError("Patient/split mismatch")
            a={k:f[rid+"_"+k] for k in ("raw","work","ref","labels","valid","target","work_valid")}
            n=cfg["seconds_per_record"]*SOURCE_FS;w=cfg["seconds_per_record"]*WORK_FS
            if (a["raw"].shape!=(n,) or a["valid"].shape!=(n,) or a["work"].shape!=(w,) or
                a["target"].shape!=(w,) or a["work_valid"].shape!=(w,) or a["ref"].ndim!=1 or a["labels"].shape!=a["ref"].shape):
                raise ValueError("Invalid cached shapes")
            if (a["valid"].dtype!=bool or a["work_valid"].dtype!=bool or a["ref"].dtype!=np.int64
                or a["raw"].dtype!=np.float32 or a["work"].dtype!=np.float32 or a["target"].dtype!=np.uint8
                or not np.isin(a["labels"],BEAT_CLASSES).all()
                or not np.isfinite(a["raw"]).all() or not np.isfinite(a["work"]).all()
                or not np.isin(a["target"],[0,1]).all() or np.any(a["ref"]<0) or np.any(a["ref"]>=n)
                or np.any(np.diff(a["ref"])<=0) or np.any(a["target"][~a["work_valid"]])):
                raise ValueError("Invalid data, reference or mask")
            if len(a["ref"])!=row["reference_beats"] or int(a["valid"][a["ref"]].sum())!=row["scored_reference_beats"]:
                raise ValueError("Reference coverage mismatch")
            if row["source_start"]!=0 or row["source_end_exclusive"]!=n or row["source_fs_hz"]!=SOURCE_FS or row["work_fs_hz"]!=WORK_FS:
                raise ValueError("Source timeline mismatch")
            records[rid]=(a,row)
    if summarize_inventory(m["records"])!=m["summary"]:
        raise ValueError("Inventory summary mismatch")
    return records,m
