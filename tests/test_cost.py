from shared.cost import CostAssumptions, frontier_cost_per_request, project


def test_frontier_cost_hand_computed():
    a = CostAssumptions(3.0, 15.0, 150, 5, 4.0, 7.0, 0.5)
    # (150 + 400/4)=250 in-tokens*3 + 5*15 = 825 per 1e6
    assert abs(frontier_cost_per_request(400, a) - 825e-6) < 1e-12


def test_project_scales_instances_with_load():
    a = CostAssumptions()
    low = project(12_000, 300, 20.0, a)
    assert low["instances_needed"] == 1 and low["savings_monthly"] > 0
    huge = project(50_000_000, 300, 20.0, a)  # 20ms * 5e7/day needs many instances
    assert huge["instances_needed"] > 1
