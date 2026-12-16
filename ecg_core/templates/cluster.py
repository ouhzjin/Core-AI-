"""Deterministic, bounded record-local complete-linkage morphology grouping.

No labels, H4 predictions, RR, or future global state enter group assignment.
"""
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import pdist

METHODS = ("waveform", "embedding")


def validate_config(c):
    if (c["schema_version"], c["purpose"], c["algorithm_version"], c["selection"]) != (
        "1.0", "h5_record_local_template_research_pilot", "h5_complete_linkage_v1",
        "train_record_mean_reference_pair_f1"):
        raise ValueError("Unsupported H5 pilot config")
    if (c["source_sampling_rate_hz"],c["work_sampling_rate_hz"],c["core_pre_samples"],
        c["core_post_samples"],c["matching_tolerance_ms"]) != (360,250,30,45,50):
        raise ValueError("H5 source/crop/match contract changed")
    if not 0 < c["waveform_min_rms_mv"] <= .01:
        raise ValueError("Invalid waveform numerical floor")
    if not 2 <= c["minimum_repeated_template_size"] <= 10 or not 1 <= c["max_record_beats"] <= 2000:
        raise ValueError("Invalid H5 bounded size")
    if set(c["similarity_grid"])!=set(METHODS):
        raise ValueError("Wrong method inventory")
    for grid in c["similarity_grid"].values():
        if not grid or len(grid)>10 or sorted(set(grid))!=grid or any(not .5 <= v < 1 for v in grid):
            raise ValueError("Invalid similarity grid")


def build_features(waves, embeddings, rows, method, cfg):
    waves=np.asarray(waves,dtype=np.float64)
    n=len(rows)
    if waves.shape!=(n,200) or not np.isfinite(waves).all():
        raise ValueError("Malformed work waves")
    core=waves[:,90-cfg["core_pre_samples"]:90+cfg["core_post_samples"]]
    core=core-core.mean(axis=1,keepdims=True)
    norms=np.linalg.norm(core,axis=1)
    masks=np.array([r["source_mask_fraction_in_crop"] for r in rows],dtype=float)
    if not np.isfinite(masks).all() or np.any((masks<0)|(masks>1)):
        raise ValueError("Invalid scope mask fraction")
    valid=(masks==1)&(norms/np.sqrt(core.shape[1])>=cfg["waveform_min_rms_mv"])
    reasons=np.where(masks!=1,"reference_scope_incomplete",
                     np.where(valid,"eligible","near_flat_core")).tolist()
    if method=="waveform":
        f=core
    elif method=="embedding":
        f=np.asarray(embeddings,dtype=np.float64)
        if f.shape!=(n,128) or not np.isfinite(f).all() or not np.allclose(np.linalg.norm(f,axis=1),1,atol=1e-5):
            raise ValueError("Malformed frozen H4 embeddings")
    else:
        raise ValueError("Unknown H5 feature method")
    normalized=np.zeros_like(f)
    normalized[valid]=f[valid]/np.linalg.norm(f[valid],axis=1,keepdims=True)
    return normalized,valid,reasons


def record_identity(rows):
    if not rows:
        return None
    key=tuple(rows[0][k] for k in ("record_id","patient_group","lead","split"))
    if any(tuple(r[k] for k in ("record_id","patient_group","lead","split"))!=key for r in rows):
        raise ValueError("Clustering across record, patient, lead or split is prohibited")
    if any(r["source_fs_hz"]!=360 or r["work_fs_hz"]!=250 for r in rows):
        raise ValueError("Source sampling rate changed")
    pos=[r["source_sample"] for r in rows]
    if any(not isinstance(v,(int,np.integer)) or v<0 for v in pos) or any(a>=b for a,b in zip(pos,pos[1:])):
        raise ValueError("Source positions must be unique chronological integers")
    return key


def cluster_record(waves, embeddings, rows, method, min_similarity, cfg, materialize=True):
    """Every observation appears once, including an explicit isolated review unit if ineligible.

    Complete linkage at cosine distance 1-s bounds *all* pair similarities in
    eligible clusters; no single-link chaining or cross-record fitting.
    """
    validate_config(cfg);identity=record_identity(rows)
    n=len(rows)
    if n>cfg["max_record_beats"]:
        raise ValueError("H5 bounded pilot exceeded; no silent truncation")
    if min_similarity not in cfg["similarity_grid"][method]:
        raise ValueError("Threshold not in frozen candidate grid")
    f,valid,reasons=build_features(waves,embeddings,rows,method,cfg)
    kept=np.flatnonzero(valid);clusters=[]
    if len(kept)>1:
        dist=np.clip(pdist(f[kept],metric="cosine"),0,2)
        z=linkage(dist,method="complete")
        labs=fcluster(z,t=1-min_similarity,criterion="distance")
        clusters.extend(kept[labs==lab] for lab in np.unique(labs))
    elif len(kept)==1:
        clusters.append(kept)
    clusters.extend(np.asarray([i],dtype=np.int64) for i in np.flatnonzero(~valid))
    clusters.sort(key=lambda v:int(v[0]))
    assigned=np.full(n,-1,dtype=np.int64);templates=[];waves=np.asarray(waves)
    for label,members in enumerate(clusters):
        assigned[members]=label
        if not materialize:
            continue
        first=int(members[0]);size=len(members)
        if valid[first]:
            fs=f[members]
            # Cosine medoid = real member with maximal mean similarity.
            representative=int(members[np.argmax(fs@fs.mean(axis=0))])
            min_sim=float(np.clip((fs@fs.T).min(),-1,1))
            if min_sim<min_similarity-1e-7:
                raise RuntimeError("Complete linkage similarity invariant violated")
            status="repeated_template_review" if size>=cfg["minimum_repeated_template_size"] else "small_template_review"
            median=np.median(waves[members],axis=0).astype(float).tolist()
        else:
            representative=first;min_sim=None;status=reasons[first];median=None
        templates.append({"template_id":f"{method}:{identity[0]}:{rows[first]['source_sample']}",
                          "record_id":identity[0],"patient_group":identity[1],"lead":identity[2],"split":identity[3],
                          "method":method,"review_status":status,"requires_review":True,
                          "auto_relabel_allowed":False,"member_count":size,
                          "member_source_samples":[int(rows[i]["source_sample"]) for i in members],
                          "representative_source_sample":int(rows[representative]["source_sample"]),
                          "min_pair_similarity":min_sim,"median_work_waveform_mv":median,
                          "work_sampling_rate_hz":250,"work_pre_samples":90,"work_post_samples":110})
    if n and np.any(assigned<0):
        raise RuntimeError("Unassigned H5 observations")
    return assigned,templates,valid
