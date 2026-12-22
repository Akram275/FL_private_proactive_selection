"""Job lists of the TMLR revision runs, one shell command per line, for experiments/run_queue.sh.

    python experiments/rev_jobs.py cpu > /tmp/cpu.jobs     # ACS (training on CPU)
    python experiments/rev_jobs.py gpu > /tmp/gpu.jobs     # images, PUMAs, FEMNIST (training on GPU)

Every job is idempotent: the drivers skip runs already in their output file, and a lock file keeps
two workers off the same regime file. Jobs are listed by priority.
"""
import sys

ACS_REG = ["label:0.1", "label:0.5", "label:1", "label:5", "classes:1", "feature:SEX:0.5", "quantity:1", "iid",
           "outliers:5:label", "outliers:5:group:RAC1P:2"]
CEL_REG = ["label:0.1", "label:0.5", "label:1", "label:5", "classes:1", "feature:Male:0.5", "quantity:1", "iid",
           "outliers:5:label", "outliers:5:group:Young:0"]
CIF_REG = ["label:0.1", "label:0.5", "label:1", "label:5", "classes:1", "classes:2", "quantity:1", "iid",
           "outliers:5:label"]
BIAS = {"acs:ACSIncome": ["biased:10:SEX:1:0.8", "grouplabel:SEX:0.5"],
        "celeba": ["biased:10:Male:0:0.8", "grouplabel:Male:0.5"]}
TASKS = ["ACSIncome", "ACSEmployment", "ACSPublicCoverage", "ACSTravelTime"]
BIAS_ARMS = "pfl,pfl_nodir,pfl_noprx,pfl_nodir+prx,labelcount,random,all"


def arms_for(reg):
    return "pfl,labelcount,random,all" + (",size_match" if reg.startswith("quantity") else "")


def q(s):
    return f'"{s}"'


def cpu():
    S = "python experiments/sweep.py --device cpu --threads 6 --class_weight balanced"
    B = "python experiments/baselines.py --device cpu --threads 6 --class_weight balanced --select_device cuda:1"
    J = []
    # 1. the simplest baseline: label counts, in every controlled regime and on the natural partition
    for r in ACS_REG:
        J.append(f"{S} --dataset acs:ACSIncome --regime {q(r)} --arms labelcount --out results/rev/het")
    for t in TASKS:
        J.append(f"{S} --dataset acs:{t} --regime natural --arms labelcount --release_seeds 5 --train_seeds 3 "
                 f"--out results/rev/natural")
    # 2. partitions where clients differ in how the label depends on the sensitive attribute
    for ps in (0, 1, 2):
        for r in BIAS["acs:ACSIncome"]:
            J.append(f"{S} --dataset acs:ACSIncome --regime {q(r)} --partition_seed {ps} --arms {BIAS_ARMS} "
                     f"--out results/rev/bias")
    for r in BIAS["acs:ACSIncome"]:
        J.append(f"{B} --dataset acs:ACSIncome --regime {q(r)} --out results/rev/bias_bl_ps0")
    # 3. release budget: training rows of the eps table (natural partition and label skew 0.1)
    for e in ("0.25", "0.5", "1.0", "2.0", "4.0", "8.0", "inf"):
        J.append(f"{S} --dataset acs:ACSIncome --regime natural --arms pfl --release_seeds 5 --train_seeds 3 "
                 f"--eps {e} --out results/rev/eps")
        J.append(f"{S} --dataset acs:ACSIncome --regime label:0.1 --arms pfl --eps {e} --out results/rev/eps")
    # 4. ablations of the release, the search, the size and the model
    for reg, rs, ts in (("natural", 5, 3), ("label:0.1", 3, 2)):
        base = f"{S} --dataset acs:ACSIncome --regime {reg} --release_seeds {rs} --train_seeds {ts} --out results/rev/ablation"
        J.append(f"{base} --arms pfl --select_dataset acs_fine:ACSIncome --tag _fine")
        J.append(f"{base} --arms pfl --pairs targeted --tag _targeted")
        J.append(f"{base} --arms pfl --sigma_method rdp --tag _rdp")
        J.append(f"{base} --arms pfl --search exh --tag _exh")
        J.append(f"{base} --arms pfl --search sa --tag _sa")
        for k in (10, 15):
            J.append(f"{base} --arms pfl,labelcount,random --k {k}")
        for arch in ("logreg", "mlp_wide"):
            J.append(f"{base} --arms pfl,random,all --arch {arch} --tag _{arch}")
    # 5. FADE next to FairFed and FedFB on the natural partition (same federations as the 2x2 table)
    for t in TASKS:
        J.append(f"python experiments/baselines.py --mode fair --fair_algos fade --fair_arms pfl,random "
                 f"--source results/phase0_cb/{t}_k5_eps1.0.jsonl --dataset acs:{t} --regime natural "
                 f"--out results/rev/fade_natural --class_weight balanced --train_seeds 3 --device cpu --threads 6")
    # 6. more partition seeds of the controlled regimes, with the selection baselines
    for ps in (1, 2):
        for r in ACS_REG:
            J.append(f"{S} --dataset acs:ACSIncome --regime {q(r)} --partition_seed {ps} --arms {arms_for(r)} "
                     f"--out results/rev/het")
    for ps in (1, 2):
        for r in ACS_REG:
            J.append(f"{B} --dataset acs:ACSIncome --regime {q(r)} --partition_seed {ps} --out results/rev/bl_ps{ps}")
    return J


def gpu():
    J = []
    for ds, regs in (("celeba", CEL_REG), ("cifar10", CIF_REG)):
        for r in regs:
            J.append(f"python experiments/sweep.py --dataset {ds} --regime {q(r)} --arms labelcount --out results/rev/het")
    for ps in (0, 1, 2):
        for r in BIAS["celeba"]:
            J.append(f"python experiments/sweep.py --dataset celeba --regime {q(r)} --partition_seed {ps} "
                     f"--arms {BIAS_ARMS} --out results/rev/bias")
    for r in BIAS["celeba"]:
        J.append(f"python experiments/baselines.py --dataset celeba --regime {q(r)} --out results/rev/bias_bl_ps0")
    # scale: about 2,350 PUMA clients, and FEMNIST writers
    for k in (50, 200):
        J.append(f"python experiments/sweep.py --dataset acs_puma:ACSIncome --regime natural --N 2346 --k {k} "
                 f"--arms pfl,labelcount,random,size_match,all --search ls_sampled --restarts 2 --n_random 10 "
                 f"--obj_device DEV --obj_dtype float32 --class_weight balanced --out results/rev/scale")
    J.append("python experiments/sweep.py --dataset femnist10 --regime natural --N 0 --k 100 "
             "--arms pfl,labelcount,random,size_match,all --search ls_sampled --restarts 2 --n_random 10 "
             "--obj_device DEV --obj_dtype float32 --out results/rev/scale")
    for ps in (1, 2):
        for ds, regs in (("celeba", CEL_REG), ("cifar10", CIF_REG)):
            for r in regs:
                J.append(f"python experiments/sweep.py --dataset {ds} --regime {q(r)} --partition_seed {ps} "
                         f"--arms {arms_for(r)} --out results/rev/het")
    for ps in (1, 2):
        for ds, regs in (("celeba", CEL_REG), ("cifar10", CIF_REG)):
            for r in regs:
                J.append(f"python experiments/baselines.py --dataset {ds} --regime {q(r)} --partition_seed {ps} "
                         f"--out results/rev/bl_ps{ps}")
    return J


if __name__ == "__main__":
    print("\n".join(cpu() if sys.argv[1] == "cpu" else gpu()))
