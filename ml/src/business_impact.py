
"""Simulate the operational and financial impact of PatientFlow AI."""

import json

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from ml.src.final_evaluation import (
    PROJECT_ROOT,
    RUN_ID,
    EXPERIMENT_ID,
    THRESHOLD,
    EXPECTED_TEST_RECORDS,
)


SCENARIOS = [
    {
        "scenario": "Conservative",
        "appointment_value": 150,
        "outreach_unit_cost": 8,
        "intervention_effectiveness": 0.10,
    },
    {
        "scenario": "Base Case",
        "appointment_value": 250,
        "outreach_unit_cost": 5,
        "intervention_effectiveness": 0.20,
    },
    {
        "scenario": "Optimistic",
        "appointment_value": 400,
        "outreach_unit_cost": 3,
        "intervention_effectiveness": 0.30,
    },
]


def main():

    report_dir = PROJECT_ROOT / "ml" / "reports" / RUN_ID

    metrics_df = pd.read_csv(
        report_dir / "final_test_metrics.csv"
    )

    if len(metrics_df) != 1:
        raise ValueError("Invalid final evaluation report.")

    metrics = metrics_df.iloc[0]

    if (
        metrics["run_id"] != RUN_ID
        or metrics["experiment_id"] != EXPERIMENT_ID
        or metrics["evaluation_split"] != "Testing"
        or not np.isclose(metrics["threshold"], THRESHOLD)
    ):
        raise ValueError("Model configuration mismatch.")

    tp = int(metrics["true_positive"])
    fp = int(metrics["false_positive"])
    tn = int(metrics["true_negative"])
    fn = int(metrics["false_negative"])

    total = tp + fp + tn + fn
    total_no_shows = tp + fn
    outreach_count = tp + fp

    if total != EXPECTED_TEST_RECORDS:
        raise ValueError("Unexpected appointment count.")

    if outreach_count != int(metrics["outreach_count"]):
        raise ValueError("Outreach reconciliation failed.")

    if outreach_count <= 0 or total_no_shows <= 0:
        raise ValueError("Invalid simulation inputs.")

    prevalence = total_no_shows / total

    random_identified = outreach_count * prevalence

    targeting_lift = tp / random_identified

    operational_summary = {
        "run_id": RUN_ID,
        "experiment_id": EXPERIMENT_ID,
        "threshold": THRESHOLD,
        "total_appointments": total,
        "total_no_shows": total_no_shows,
        "no_show_rate": prevalence,
        "outreach_count": outreach_count,
        "outreach_rate": outreach_count / total,
        "identified_no_shows": tp,
        "false_positive_outreach": fp,
        "missed_no_shows": fn,
        "random_expected_no_shows": random_identified,
        "additional_no_shows_identified": (
            tp - random_identified
        ),
        "targeting_lift": targeting_lift,
        "targeting_improvement_pct": (
            targeting_lift - 1
        ) * 100,
    }

    results = []

    for scenario in SCENARIOS:

        value = scenario["appointment_value"]
        cost = scenario["outreach_unit_cost"]
        effectiveness = scenario[
            "intervention_effectiveness"
        ]

        recovered = tp * effectiveness

        random_recovered = (
            random_identified * effectiveness
        )

        contribution = recovered * value

        outreach_cost = outreach_count * cost

        net_benefit = contribution - outreach_cost

        random_net_benefit = (
            random_recovered * value - outreach_cost
        )

        roi = net_benefit / outreach_cost

        break_even = outreach_cost / (tp * value)

        results.append({
            **scenario,
            "expected_recovered_appointments": recovered,
            "expected_random_recovered_appointments": (
                random_recovered
            ),
            "recovered_contribution": contribution,
            "total_outreach_cost": outreach_cost,
            "estimated_net_benefit": net_benefit,
            "random_net_benefit": random_net_benefit,
            "incremental_benefit_vs_random": (
                net_benefit - random_net_benefit
            ),
            "outreach_only_roi_pct": roi * 100,
            "break_even_effectiveness_pct": (
                break_even * 100
            ),
            "simulation_only": True,
        })

    results_df = pd.DataFrame(results)

    output_dir = report_dir / "business"
    output_dir.mkdir(exist_ok=True)

    results_df.to_csv(
        output_dir / "roi_scenarios.csv",
        index=False,
    )

    with (output_dir / "operational_summary.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(
            operational_summary,
            file,
            indent=4,
        )

    # Compare AI targeting against random outreach.
    fig, ax = plt.subplots(figsize=(8, 5))

    bars = ax.bar(
        ["Random Outreach", "AI-driven Outreach"],
        [random_identified, tp],
        color=["#94A3B8", "#2563EB"],
    )

    ax.bar_label(bars, fmt="%.0f", padding=4)

    ax.set_title("No-show Identification at Equal Outreach Volume")
    ax.set_ylabel("No-shows identified (expected / observed)")
    ax.set_ylim(0, max(tp, random_identified) * 1.2)

    fig.tight_layout()

    fig.savefig(
        output_dir / "outreach_comparison.png",
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(fig)

    # Compare hypothetical financial scenarios.
    fig, ax = plt.subplots(figsize=(9, 5))

    x = np.arange(len(results_df))

    ax.bar(
        x - 0.18,
        results_df["random_net_benefit"],
        width=0.36,
        label="Random Outreach",
        color="#94A3B8",
    )

    ax.bar(
        x + 0.18,
        results_df["estimated_net_benefit"],
        width=0.36,
        label="AI-driven Outreach",
        color="#2563EB",
    )

    ax.set_xticks(x)
    ax.set_xticklabels(results_df["scenario"])
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_ylabel("Estimated Net Benefit (USD)")
    ax.set_title("Hypothetical Business Impact Scenarios")
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        output_dir / "roi_scenarios.png",
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(fig)

    metadata = {
        "run_id": RUN_ID,
        "experiment_id": EXPERIMENT_ID,
        "evaluation_split": "Testing",
        "simulation_only": True,
        "clinical_intervention_validated": False,
        "model_retrained": False,
        "threshold_tuned": False,
        "limitations": [
            "Financial assumptions are hypothetical.",
            "Intervention effectiveness is not validated.",
            "Random outreach uses expected values.",
            "Equal intervention effectiveness is assumed.",
            "AI infrastructure and maintenance costs are excluded.",
            "Results apply to the historical test cohort only.",
        ],
    }

    with (output_dir / "business_metadata.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(metadata, file, indent=4)

    print("=" * 70)
    print("PatientFlow AI - Business Impact Simulation")
    print("=" * 70)

    print(f"Total appointments: {total:,}")
    print(f"Total no-shows: {total_no_shows:,}")
    print(f"Outreach count: {outreach_count:,}")
    print(f"AI identified no-shows: {tp:,}")
    print(f"Random expected no-shows: {random_identified:.2f}")
    print(f"Targeting lift: {targeting_lift:.4f}x")

    print("\nBusiness Scenarios")
    print("-" * 70)

    display_columns = [
        "scenario",
        "expected_recovered_appointments",
        "total_outreach_cost",
        "estimated_net_benefit",
        "incremental_benefit_vs_random",
        "outreach_only_roi_pct",
    ]

    print(
        results_df[display_columns]
        .round(2)
        .to_string(index=False)
    )

    print("=" * 70)
    print("Appointment reconciliation: PASS")
    print("Outreach reconciliation: PASS")
    print("Model retraining performed: False")
    print("Threshold tuning performed: False")
    print("Clinical intervention validated: False")
    print(f"Reports saved: {output_dir}")
    print("Business impact simulation completed.")


if __name__ == "__main__":
    main()
