import pandas as pd
from mesa.batchrunner import batch_run
from model import MisinformationModel


# Number of replicate seeds per cell
NUM_REPS = 30
CASCADE_THRESHOLD = 0.25

# Parameters held constant across every run (baseline values)
COMMON = {
    "N": 500,
    "mimicry_threshold": 0.15,
    "B0": 6,
    "recovery": 0.5,
    "max_steps": 200,
    "avg_degree": 6,
    "ba_attachment": 3,
    "c_H": 0.8,
    "c_L": 0.2,
    "cascade_threshold": CASCADE_THRESHOLD,
    "seed": list(range(NUM_REPS)), 
}

# Run cost and outbreak designs separately, then combine them with a design label

# Design1 cost: vary verification cost, topology, credibility, and capacity correlation; Baseline outbreak: 5 random seeds; Total 1440 runs
cost_design = {
    **COMMON,
    "network_type": ["random", "scale_free"],
    "credibility_corr": ["positive", "negative"],
    "verification_cost": [1, 3, 5, 7],
    "capacity_cred_corr": [1.0, 0.0, -1.0],  # +1 coupled (old model) / 0 independent / -1 anticorrelated
    "num_seeds": 5,
    "seed_placement": "random",
}

# Design2 outbreak: vary seed count, seed placement, topology, and credibility; Baseline cost/capacity: C=5, capacity_cred_corr=1.0; Total 1200 runs
outbreak_design = {
    **COMMON,
    "network_type": ["random", "scale_free"],
    "credibility_corr": ["positive", "negative"],
    "verification_cost": 5,
    "capacity_cred_corr": 1.0,
    "num_seeds": [1, 5, 10, 25, 50],
    "seed_placement": ["random", "hubs"],
}


def run_design(name, params):
    results = batch_run(
        MisinformationModel,
        parameters=params,
        max_steps=params["max_steps"],
        number_processes=1,  
        data_collection_period=-1, 
        display_progress=True,
    )
    df = pd.DataFrame(results)
    df["design"] = name
    print(f"[{name}] {len(df)} runs")
    return df


if __name__ == "__main__":

    df_cost = run_design("cost", cost_design)
    df_outbreak = run_design("outbreak", outbreak_design)
    df = pd.concat([df_cost, df_outbreak], ignore_index=True)

    out_path = "batch_results.csv"
    df.to_csv(out_path, index=False)
    print(f"\nSaved {len(df)} total runs to {out_path}")

    df["cascade"] = (df["share_proportion"] >= CASCADE_THRESHOLD).astype(int) # Add derived outcomes after the model run

    # Cost-design: baseline capacity correlation only
    base = df[(df["design"] == "cost") & (df["capacity_cred_corr"] == 1.0)]
    print("\n[cost design, capacity_cred_corr=+1] Mean share_proportion by condition:")
    print(base.groupby(["network_type", "credibility_corr", "verification_cost"])["share_proportion"]
          .agg(["mean", "std"]).round(3))

    # Decoupling: capacity vs. credibility
    capd = df[df["design"] == "cost"]
    print("\n[cost design] Mean share_proportion by capacity_cred_corr (averaged over cost):")
    print(capd.groupby(["network_type", "credibility_corr", "capacity_cred_corr"])["share_proportion"]
          .mean().round(3))

    # Outbreak-design
    ob = df[df["design"] == "outbreak"]
    print("\n[outbreak design] Mean share_proportion by num_seeds and placement:")
    print(ob.groupby(["network_type", "credibility_corr", "seed_placement", "num_seeds"])["share_proportion"]
          .mean().round(3))
