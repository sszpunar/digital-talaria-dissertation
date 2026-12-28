"""
tools/domain_cutoffs.py
---------------------
Digital Talaria - out-of-domain cut-offs: each arm's cut-off and set on the study cohort, per world, on a given tree.

The out-of-domain definitions: each arm's cut-off is its training rows' maximum |z| over its runner-side (context)
inputs, history-built ones included, plan inputs excluded; an evaluation runner is outside if a static runner input's
|z| exceeds that cut-off (strictly); the inputs are unbounded; each arm is on its own training logs. Pooled over the
five training seeds and over the arms. A runner column with zero spread on the training rows is not live; type_blind
contributes no runner; TFN's 32 graph columns, 3-34, are pseudo-z with the training rows' own mean and population SD;
each TFN configuration is trained for this computation only (no policy run, no selection, no outcome read or kept).

Each arm's reading is also written as an out_of_domain.CutoffRecord, the form
src/evaluation/out_of_domain.cohort_set reads. For each record the tool checks, and refuses on a mismatch:
  - out_of_domain's arithmetic: cohort_set over the evaluation runners, with the arm's own static rows, gives the ids
    the arm's own rule gives, exactly;
  - where the record names an extractor (every arm but the TFN family, whose graph columns come from its trained
    graph encoder): the extractor, read from each starting profile, gives the arm's own static rows, exactly, and
    cohort_set reading the profiles alone gives the same ids. That is the reading the confirmatory cohort's set uses
    at its generation.

    python -X utf8 -B tools/domain_cutoffs.py <arm|tfn> <name> <label> <tree> <base for the temporary directory>
        <turnover|monotone> <out dir> <profiles dir: profiles.json, profiles.csv, provenance.json>

Prints one JSON line (counts, cut-offs, hashes, the records; no outcome) and writes <out dir>/<label>.ids.json (the
outside ids per seed) and <out dir>/<label>.records.json (the records, and the union as an OutOfDomainSet with its
hash).

Modes:
    arm <name>      name in logreg, xgb, xgb-fixed, logreg-interaction, sasrec, transformer, two_tower
    tfn <config>    config in TFN, TFN-noB, TFN-noG, TFN-noUq, TFN-noMh, TFN-noS, TFN-noA, TFN-no-fitness,
                    TFN-no-constraint, TFN-replicate
"""
import contextlib, hashlib, io, json, os, shutil, sys, tempfile
from pathlib import Path

mode, name, label, tree, base, world, outdir, PROFILES = sys.argv[1:9]
tree = Path(tree).resolve()
PROFILES = Path(PROFILES).resolve()
sys.path.insert(0, str(tree))
SEEDS = (42, 1042, 2042, 3042, 4042)
EVAL_BY_ID = {}
SEED = [None]
EXTRACTOR_OF = {"logreg": "logreg_runner_features", "xgb": "xgb_runner_features",
                "xgb-fixed": "xgb_runner_features", "logreg-interaction": "logreg_runner_features_f32",
                "sasrec": "sequence_runner_features", "transformer": "sequence_runner_features",
                "two_tower": "two_tower_continuous"}
from src.evaluation import out_of_domain as OOD   # noqa: E402  (from the tree)


class Stop(Exception):
    pass


def h(ids):
    """The id hash: sha256 of the sorted ids, comma-joined."""
    return hashlib.sha256(",".join(sorted(ids)).encode()).hexdigest()


def rule(Ts, ms, ss, Td, md, sd_, Es, ev_ids):
    """The context reading (threshold, count), in float64."""
    import numpy as np
    Ts, ms, ss, Es = (np.asarray(a, np.float64) for a in (Ts, ms, ss, Es))
    live = ss != 0
    thr_static = float(np.abs((Ts - ms) * ss)[:, live].max())
    thr_hist = 0.0
    if Td is not None:
        Td, md, sd_ = (np.asarray(a, np.float64) for a in (Td, md, sd_))
        dl = sd_ != 0
        if dl.any() and len(Td):
            thr_hist = float(np.abs((Td - md) * sd_)[:, dl].max())
    cut = max(thr_static, thr_hist)
    ze = np.abs((Es - ms) * ss)[:, live].max(1)
    out = sorted(i for i, m in zip(ev_ids, ze) if m > cut)
    return {"live_static": int(live.sum()), "static_columns": int(len(live)), "cutoff": cut,
            "cutoff_hex": float(cut).hex(), "cutoff_from": "history" if thr_hist > thr_static else "static",
            "thr_static": thr_static, "thr_history": thr_hist, "eval_max_static_z": float(ze.max()),
            "outside": len(out), "ids_sha256": h(out)}, out

_cutoff_rule = rule


def _check(rec, Es, ev_ids, out):
    """The record read by out_of_domain gives the arm's own ids; with an extractor, from the profiles alone."""
    import numpy as np
    profiles = [EVAL_BY_ID[i] for i in ev_ids]
    if Es is not None:
        got = OOD.cohort_set(profiles, [rec], cohort="study", world=world,
                             static_inputs={(rec.arm, rec.seed): np.asarray(Es)})
        if list(got.ids) != list(out):
            raise SystemExit(f"{rec.arm} seed {rec.seed}: out_of_domain's arithmetic gives other ids")
    if rec.extractor != "supplied":
        X = OOD._inputs(profiles, rec, None)
        if Es is not None and not np.array_equal(X, np.asarray(Es).astype(rec.input_dtype)):
            raise SystemExit(f"{rec.arm} seed {rec.seed}: the extractor does not give the arm's own static rows")
        got = OOD.cohort_set(profiles, [rec], cohort="study", world=world)
        if list(got.ids) != list(out):
            raise SystemExit(f"{rec.arm} seed {rec.seed}: the profiles alone give other ids")


def rule(Ts, ms, ss, Td, md, sd_, Es, ev_ids):
    """The cut-off rule, and its reading as an out_of_domain.CutoffRecord (float64, as the rule computes)."""
    import numpy as np
    r, out = _cutoff_rule(Ts, ms, ss, Td, md, sd_, Es, ev_ids)
    rec = OOD.CutoffRecord(arm=name, seed=int(SEED[0]), mean=tuple(np.asarray(ms, np.float64).tolist()),
                           scale=tuple(np.asarray(ss, np.float64).tolist()),
                           live=tuple(bool(x) for x in (np.asarray(ss, np.float64) != 0)), cutoff=float(r["cutoff"]),
                           extractor=EXTRACTOR_OF.get(name, "supplied") if mode == "arm" else "supplied",
                           input_dtype="float64")
    _check(rec, Es, ev_ids, out)
    r["record"] = rec.as_dict()
    return r, out


def split():
    from src.data_gen.profile_generator import load_profiles
    from src.simulation.training_split import build_training_split
    profiles = load_profiles(str(PROFILES / "profiles.json"))
    training, evaluation = build_training_split(profiles)
    EVAL_BY_ID.update((p.runner_id, p) for p in evaluation)
    return profiles, training, evaluation


def arm(t):
    """One non-TFN arm at training seed t: its own logs, its own statistics, no fit."""
    import numpy as np
    from src.data_gen.validation_runners import validation_runners
    from src.data_gen.log_store import LogStore
    profiles, training, evaluation = split()
    ev_ids = [p.runner_id for p in evaluation]
    if name in ("logreg", "xgb"):
        mod = __import__(f"src.simulation.{name}_simulation", fromlist=["x"])
        rec = __import__(f"src.models.{name}.{name}_recommender", fromlist=["x"])
        s = getattr(mod, {"logreg": "LogRegSimulation", "xgb": "XGBSimulation"}[name])(seed=t, world=world)
        s._generate_training_logs(training)
        X = rec.build_training_data(profiles, mod.TRAINING_DIR)[0].astype(np.float64)
        npl = rec.N_PLAN_FEATURES if name == "logreg" else 5
        m, sd = X.mean(0), X.std(0)
        sc = np.where(sd > 0, 1 / np.where(sd > 0, sd, 1), 0.0)
        assert X.shape[1] == 23 + npl + 9, X.shape
        E = np.stack([rec._runner_features(p) for p in evaluation]).astype(np.float64)
        r, out = rule(X[:, :23], m[:23], sc[:23], X[:, 23 + npl:], m[23 + npl:], sc[23 + npl:], E, ev_ids)
        r.update(rows=int(X.shape[0]), history_columns=int(X.shape[1] - 23 - npl))
        return r, out
    if name == "xgb-fixed":   # the arm's own functions
        from src.simulation import xgb_fixed_simulation as mod
        from src.models.xgb import xgb_fixed_recommender as xf
        s = mod.XGBFixedSimulation(seed=t, world=world)
        s._generate_training_logs(training)
        X, _ = xf.build_training_data(profiles, mod.TRAINING_DIR)
        c = xf.out_of_domain_cutoff(X)
        out = xf.out_of_domain_runners(evaluation, c)
        rec = OOD.CutoffRecord.from_xgb_fixed(arm=name, seed=t, cutoff=c)
        _check(rec, None, [p.runner_id for p in evaluation], sorted(out))
        return {"rows": int(X.shape[0]), "live_static": int(np.sum(c["live"])), "static_columns": 23,
                "cutoff": float(c["cutoff"]), "cutoff_hex": float(c["cutoff"]).hex(), "cutoff_from": "static",
                "outside": len(out), "ids_sha256": h(out), "history_columns": 0,
                "record": rec.as_dict()}, sorted(out)
    if name == "logreg-interaction":   # the arm's own fitting-row standardisation
        from src.simulation import logreg_interaction_simulation as mod
        from src.models.logreg import logreg_interaction_recommender as li, logreg_recommender as lr
        from src.models import input_range as ir
        s = mod.LogRegInteractionSimulation(seed=t, world=world)
        s._generate_training_logs(training)
        X, y, g = li.build_training_data(profiles, mod.TRAINING_DIR)
        assert li.TUNING_SETTINGS is None   # untuned: the fit is on every training runner's rows (train())
        Xc = ir.clip(X, ir.fit_range(X, range(X.shape[1])))   # as fit_pipeline feeds InteractionDesign
        assert np.array_equal(Xc, X)
        d = li.InteractionDesign().fit(Xc)
        sd = np.asarray(Xc, np.float64).std(axis=0)
        n = li.N_RUNNER_FEATURES
        live = sd[:n] > 0.0   # a zero-spread runner column is not live
        sc = np.where(live, 1.0 / d.scale_[:n], 0.0)
        E = np.stack([lr._runner_features(p) for p in evaluation]).astype(np.float32)   # as candidate_rows builds it
        r, out = rule(Xc[:, :n], d.mean_[:n], sc, None, None, None, E, ev_ids)
        dead = ~live
        E64 = E.astype(np.float64)
        r.update(rows=int(X.shape[0]), history_columns=0, zero_spread_columns=np.flatnonzero(dead).tolist(),
                 ev_differing_on_zero_spread=int(np.any(E64[:, dead] != d.mean_[:n][dead], axis=1).sum())
                 if dead.any() else 0)
        return r, out
    if name in ("sasrec", "transformer"):
        mod = __import__(f"src.simulation.{name}_simulation", fromlist=["x"])
        M = __import__({"sasrec": "src.models.sasrec.sasrec_recommender",
                        "transformer": "src.models.transformer.transformer_recommender"}[name], fromlist=["x"])
        from src.models.transformer import sequence_encoder as se
        cls = {"sasrec": "SASRecSimulation", "transformer": "TransformerSimulation"}[name]
        s = getattr(mod, cls)(seed=t, world=world)
        s._generate_training_logs(training)
        held = validation_runners(LogStore(log_dir=mod.TRAINING_DIR).load_all_runners())   # as the arm's train()
        cap, toks = {}, []
        ra = se.nzv.assert_rule_does_not_fire

        def s_a(X, g, armname):
            if armname == "sequence_encoder.corpus_statistics":
                cap["corpus"] = np.asarray(X, np.float64).copy()
            return ra(X, g, armname)
        rnt = M.normalize_token

        def s_nt(tok, st):
            toks.append(np.asarray(tok, np.float64).copy())
            return rnt(tok, st)
        se.nzv.assert_rule_does_not_fire, M.normalize_token = s_a, s_nt
        try:
            st = M.corpus_statistics(profiles, mod.TRAINING_DIR, held_out=held)
            o = M.build_training_data(profiles, mod.TRAINING_DIR, st)
        finally:
            se.nzv.assert_rule_does_not_fire, M.normalize_token = ra, rnt
        rids = np.asarray(o[3])
        T = np.stack(toks)
        assert len(T) == len(rids), (len(T), len(rids))
        cand = T[~np.isin(rids, sorted(held))]
        cor, mu, sd = cap["corpus"], np.asarray(st["mean"], np.float64), np.asarray(st["sd"], np.float64)
        sc = np.where(sd > 0, 1 / np.where(sd > 0, sd, 1), 0.0)
        nr, npl, na = se.N_RUNNER_FEATURES, se.N_PLAN_FEATURES, se.N_ADHERENCE_FEATURES
        assert se.TOKEN_DIM == cor.shape[1] == nr + npl + na + se.N_PARITY_FEATURES
        # history-built: the adherence and distance columns (43, 44) and the parity set; plan and week position out
        dyn = np.r_[nr + npl:nr + npl + 2, nr + npl + na:se.TOKEN_DIM]
        assert se.WEEK_POSITION_COLUMN == nr + npl + 2
        E = np.stack([se._runner_feature_vector(p) for p in evaluation]).astype(np.float64)
        r, out = rule(cor[:, :nr], mu[:nr], sc[:nr], np.vstack([cor[:, dyn], cand[:, dyn]]), mu[dyn], sc[dyn], E,
                      ev_ids)
        r.update(rows=int(cor.shape[0]), candidate_rows=int(cand.shape[0]), history_columns=int(len(dyn)))
        return r, out
    if name == "two_tower":
        from src.training import two_tower_pretrain as tt
        from src.models.two_tower import runner_tower as rt
        np.random.seed(t)   # as TwoTowerPretrain.run() seeds before its logs
        tt._generate_training_logs(training, world)
        held = validation_runners(p.runner_id for p in training)   # as run()
        st = {}
        o = tt._build_numpy_dataset(profiles, stats=st, held_out=held)
        r_cont, rids = o[0], o[-1]
        fit = ~np.isin(rids, sorted(held))
        rm, rs = np.asarray(st["runner_mean"], np.float64), np.asarray(st["runner_std"], np.float64)
        Rr = np.asarray(r_cont[fit], np.float64) * (rs + 1e-8) + rm   # the fit rows, unnormalised
        nc = rt.N_CONTINUOUS_FEATURES
        sc = 1 / (rs + 1e-8)
        E = np.stack([rt.extract_continuous_features(p) for p in evaluation]).astype(np.float64)
        r, out = rule(Rr[:, :nc], rm[:nc], sc[:nc], Rr[:, nc:], rm[nc:], sc[nc:], E, ev_ids)
        r.update(rows=int(fit.sum()), history_columns=int(Rr.shape[1] - nc))
        return r, out
    raise SystemExit(f"unknown arm {name}")


def tfn(t):
    """One TFN-family configuration at training seed t, trained by the replicate matrix's calls
    (ReplicateCell._train), then its scored runners attached (as simulate() does first); no week is run."""
    import numpy as np
    from src.models.tfn import cross_attention_scorer as cas, tfn_recommender as tfr
    from src.simulation import run_stores
    from src.simulation import replicate_matrix as rm
    assert tuple(rm.TRAINING_SEEDS) == SEEDS
    cap = []
    real = cas.CrossAttentionScorer._fit_standardization
    stop_after = name == "TFN-noG"   # no g: its statistics alone, fitted before any epoch (keep only what the set needs)

    def spy(self, R, P, *a, **k):
        real(self, R, P, *a, **k)
        cap.append({"R": np.asarray(R, np.float32).copy(), "g": np.asarray(k.get("groups")).copy(),
                    "graph": bool(k.get("graph"))})
        if stop_after:
            raise Stop()
    cas.CrossAttentionScorer._fit_standardization = spy
    try:
        if name in rm.TFN_LABELS or name in rm.TFN_REPLICATES:
            from src.simulation import tfn_simulation as m
            orch = m.TFNSimulation(seed=t, world=world)
            all_p, training, simulation = orch.prepare()
            spec = rm.TFN_REPLICATES.get(name, name)
            s = m.TFNConfigSimulation(next(c for c in tfr.ALL_CONFIGS if c.label == spec), seed=t, label=name,
                                      world=world)
            if name in rm.TFN_REPLICATES:
                s.recommender.scorer.seed_training_stream(t + rm.TFN_REPLICATE_DRAW_OFFSET)
            try:
                s.train(all_p, training, **run_stores.stores_kw(orch))
            except Stop:
                pass
            rec, scored = s.recommender, simulation
        else:
            name_mod, cls = rm.MODULES[name]
            m = __import__(f"src.simulation.{name_mod}", fromlist=["x"])
            s = getattr(m, cls)(seed=t, world=world)
            s.prepare()
            rec = s._recommender
            training, simulation = s._split
            scored = ([m._zero_fitness_features(p) for p in simulation] if name == "TFN-no-fitness"
                      else simulation)
    finally:
        cas.CrossAttentionScorer._fit_standardization = real
    assert len(cap) == 1, len(cap)
    run_stores.attach_scored(rec, scored)
    EVAL_BY_ID.update((p.runner_id, p) for p in scored)
    cfg = rec.config
    R, groups = cap[0]["R"].astype(np.float64), cap[0]["g"]
    sc_ = rec.scorer
    cm, cs = sc_.ctx_mean.astype(np.float64), sc_.ctx_scale.astype(np.float64)
    G = list(cas.GRAPH_CONTEXT_COLUMNS)
    assert G == list(range(3, 35)) and cas.RUNNER_CONTEXT_DIM == 58
    ev_ids = [p.runner_id for p in scored]
    ms, ss = cm[3:49].copy(), cs[3:49].copy()
    extra = {}
    if cfg.use_graph:
        assert cap[0]["graph"] and rec.graph_encoder.is_trained
        Gtr = np.stack([rec.graph_encoder.encode(str(r)) for r in groups]).astype(np.float64)
        R[:, G] = Gtr
        gm, gsd = Gtr.mean(0), Gtr.std(0)   # the training rows' own mean and population SD
        gsc = np.where(gsd > 0, 1 / np.where(gsd > 0, gsd, 1), 0.0)   # a zero-spread column is not live (pseudo-z)
        ms[:32], ss[:32] = gm, gsc
        Eg = np.stack([rec.graph_encoder.encode(i) for i in ev_ids]).astype(np.float64)
        extra["g_live"] = int((gsc != 0).sum())
    else:
        Eg = np.zeros((len(ev_ids), 32))
    Ep = np.stack([rec._profile_features[i] for i in ev_ids]).astype(np.float64)
    hist = np.r_[0:3, 49:58]
    r, out = rule(R[:, 3:49], ms, ss, R[:, hist], cm[hist], cs[hist], np.hstack([Eg, Ep]), ev_ids)
    r.update(rows=int(R.shape[0]), history_columns=int(len(hist)), use_graph=bool(cfg.use_graph),
             trained=not stop_after, training_runners_in_rows=len(set(groups.tolist())), **extra)
    if not stop_after:
        r["stop_record"] = getattr(sc_, "stop_record", None)
    return r, out


def main():
    res, ids = {}, {}
    for t in SEEDS:
        SEED[0] = t
        r, out = (arm if mode == "arm" else tfn)(t)
        res[str(t)], ids[str(t)] = r, out
    return res, ids


for k in ("TALARIA_ACTION_AUDIT",):
    os.environ.pop(k, None)
back, tmp = os.getcwd(), tempfile.mkdtemp(prefix="domain_cutoffs_", dir=base)
os.makedirs(os.path.join(tmp, "data", "profiles"))
for f in ("profiles.json", "profiles.csv", "provenance.json"):
    shutil.copyfile(PROFILES / f, os.path.join(tmp, "data", "profiles", f))
os.chdir(tmp)
try:
    with contextlib.redirect_stdout(io.StringIO()):
        res, ids = main()
finally:
    os.chdir(back)
    shutil.rmtree(tmp, ignore_errors=True)
union = sorted(set().union(*map(set, ids.values())))
study_set = OOD.OutOfDomainSet.of(cohort="study", world=world, ids=union, arms=[name] if union else [])
records = [res[str(t)]["record"] for t in SEEDS]
line = {"label": label, "mode": mode, "name": name, "world": world, "tree": tree.name, "per_seed": res,
        "union_over_seeds": len(union), "union_ids_sha256": h(union), "union_set_sha256": study_set.sha256,
        "pid": os.getpid(), "temporary_directory_deleted": not os.path.exists(tmp)}
Path(outdir, f"{label}.ids.json").write_text(json.dumps(ids, sort_keys=True), encoding="utf-8")
Path(outdir, f"{label}.records.json").write_text(json.dumps(
    {"records": records, "study_set": {"cohort": study_set.cohort, "world": study_set.world, "ids": list(study_set.ids),
                                       "sha256": study_set.sha256, "arms": list(study_set.arms)}}, sort_keys=True),
    encoding="utf-8")
print(json.dumps(line, sort_keys=True, default=str))
