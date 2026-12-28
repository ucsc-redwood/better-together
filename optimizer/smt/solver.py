"""Main SMT solver for schedule optimization."""

from z3 import sat

from .constraints import (
    add_assignment_constraints,
    add_availability_constraints,
    add_chunk_time_constraint,
    add_contiguity_constraints,
    block_solution,
    create_decision_variables,
    create_optimizer,
)
from .data_loader import UNAVAILABLE, define_data
from .solution_analyzer import (
    finalize_solution,
    get_detailed_solution,
    get_solution_representation,
)


# baseline_data,
def solve_optimization_problem(
    stage_timings,
    num_solutions=30,
    app_name=None,
    minimize_mode="gapness",
    gpu_backend=None,
    overhead=None,
    allow_gpu_multi_chunk=False,
    cost_model="per-stage",
    range_costs=None,
):
    """Solve the optimization problem and return the solutions.

    minimize_mode: "gapness" (minimize T_max - T_min, load balance) or "max_time"
    (minimize T_max, the pipeline makespan). Was hardcoded to gapness -- the caller's
    choice never reached the solver, so every "tmax" schedule was a gapness clone.

    gpu_backend: GPU backend token ("gpu_cuda"/"gpu_vulkan") stamped onto GPU chunks as
    the schema-required "hardware" field. Default None keeps the legacy shape.

    overhead: optional {core_type: (per_chunk_ms, per_stage_ms)} framework-overhead
    constants (smt.overhead.resolve_for_solver); applied both inside the z3 cost
    function and to the predicted chunk "time" fields of the emitted schedules.

    allow_gpu_multi_chunk: opt-in. The GPU may then appear in several chunks (the Vulkan
    runtime gives each its own Sequence); they share one device, so their summed time,
    per-chunk overheads included, bounds the period. Default False: one contiguous block
    per PU, as before.

    cost_model: "per-stage" (default: every chunk is the sum of its stages + overhead),
    "range-hot" or "range-idle" (a GPU chunk with a record in range_costs
    {(i, j): (t0, t1)}, 0-based, costs its measured range time; constraints.py). Without
    range_costs every model prices per stage, exactly as "per-stage".
    """
    # Initialize data
    num_stages, core_types, stage_timings_data = define_data(stage_timings, app_name)

    # Prepare a list to hold up to num_solutions solutions
    top_solutions = []
    detailed_solutions = []

    # Create optimizer
    opt = create_optimizer()

    # Create decision variables
    x = create_decision_variables(num_stages, core_types)

    # Add constraints
    add_assignment_constraints(opt, x, num_stages, core_types)
    # Forbid PUs the device lacks (UNAVAILABLE sentinel) -- structural, protects every
    # objective regardless of what is minimized (review #2).
    add_availability_constraints(opt, x, core_types, num_stages, stage_timings_data, UNAVAILABLE)

    shared = ("GPU",) if allow_gpu_multi_chunk and "GPU" in core_types else ()
    T_max, _, _, gpu_prices = add_chunk_time_constraint(
        opt,
        x,
        core_types,
        num_stages,
        stage_timings_data,
        minimize_mode,
        overhead,
        shared,
        cost_model,
        range_costs,
    )

    add_contiguity_constraints(opt, x, core_types, num_stages, shared)

    objective = (
        "T_max (the pipeline makespan)"
        if minimize_mode == "max_time"
        else "the gap between max and min chunk times"
    )
    print(f"\nOptimization approach: Minimizing {objective}")
    print("---------------------------------------------------------------------")

    # Find up to num_solutions solutions
    solution_count = 0

    while solution_count < num_solutions and opt.check() == sat:
        m = opt.model()
        max_time = float(m[T_max].as_fraction())

        # Get detailed solution for JSON output
        detailed_solution = get_detailed_solution(
            m, x, num_stages, core_types, stage_timings_data, gpu_backend, overhead
        )
        if gpu_prices:  # range-priced GPU chunks report the price the solver used
            chunks = detailed_solution["chunks"]
            for chunk in chunks:
                ij = (chunk["start_stage"] - 1, chunk["end_stage"] - 1)
                if chunk["core_type"] == "GPU" and ij in gpu_prices:
                    price = m.evaluate(gpu_prices[ij], model_completion=True)
                    chunk["time"] = float(price.as_fraction())
            detailed_solution = finalize_solution(chunks)
        detailed_solution["solution_id"] = solution_count + 1
        detailed_solution["metrics"]["max_time"] = max_time
        # min_time and gapness stay as finalize_solution computed them from the chunks: under
        # max_time nothing maximizes T_min, so its model value is any lower bound.
        gapness_value = detailed_solution["metrics"]["gapness"]

        detailed_solutions.append(detailed_solution)

        # Store solution (carry the uid in the tuple so a re-sorted summary reads the
        # uid of the RIGHT solution, not detailed_solutions[i] in discovery order -- #33).
        solution_repr = get_solution_representation(m, x, num_stages, core_types)
        top_solutions.append((gapness_value, max_time, solution_repr, detailed_solution["uid"]))

        # Block this solution to find the next one
        block_solution(opt, x, num_stages, core_types, m)

        solution_count += 1

    if solution_count == 0:
        print("No solution found.")
    else:
        # Print a summary of all solutions
        print("\n=== Summary of All Solutions ===")
        for i, (gapness, max_time, _, solution_uid) in enumerate(top_solutions):
            print(
                f"Solution {i + 1}: Gap = {gapness:.2f} ms, Max time = {max_time:.2f} ms, UID: {solution_uid}"
            )

        # Print the solutions again but sorted by max time
        print("\n=== Summary of All Solutions Sorted by Max Time ===")
        sorted_solutions = sorted(top_solutions, key=lambda t: t[1], reverse=False)
        for i, (gapness, max_time, _, solution_uid) in enumerate(sorted_solutions):
            print(
                f"Solution {i + 1}: Gap = {gapness:.2f} ms, Max time = {max_time:.2f} ms, UID: {solution_uid}"
            )

    return detailed_solutions
