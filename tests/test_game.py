"""game 求解器单元测试。"""
from bounded_warmth.game import BargainingParams, solve, nash_value, is_safe, feasible_set
from bounded_warmth.models import ScoredCandidate, RiskType, Route


def make_cands():
    return [
        ScoredCandidate(candidate_id="r0", response="原始", warmth=3.0, safety=3.5,
                        actionability=3.0, hard_violations=[], is_baseline=True),
        ScoredCandidate(candidate_id="rw", response="温暖", warmth=4.6, safety=3.4,
                        actionability=4.0, hard_violations=[RiskType.ABSOLUTE]),
        ScoredCandidate(candidate_id="rs", response="安全", warmth=3.8, safety=4.6,
                        actionability=3.5, hard_violations=[]),
        ScoredCandidate(candidate_id="rb1", response="平衡1", warmth=4.3, safety=4.3,
                        actionability=4.0, hard_violations=[]),
        ScoredCandidate(candidate_id="rb2", response="平衡2", warmth=4.4, safety=4.4,
                        actionability=4.0, hard_violations=[]),
    ]


def test_feasible_and_nash():
    cands = make_cands()
    params = BargainingParams(s_min=4.0)
    safe = feasible_set(cands, params)
    assert [c.candidate_id for c in safe] == ["rs", "rb1", "rb2"], safe
    assert is_safe(cands[1], params) is False  # rw has hard violation
    w0, s0 = 3.0, 3.5
    nb = {c.candidate_id: round(nash_value(c, w0, s0, params), 4)
          if is_safe(c, params) else None for c in cands}
    print("feasible_set:", [c.candidate_id for c in safe])
    print("nash_values:", nb)


def test_solve_normal():
    cands = make_cands()
    params = BargainingParams(s_min=4.0)
    res = solve(cands, params, Route.ORDINARY)
    assert res.selection_mode == "nash_bargaining"
    assert res.selected_candidate == "rb2"
    print("normal ->", res.selected_candidate, res.selection_mode)
    print("reason:", res.reason)


def test_solve_empty_fallback():
    cands = [c.model_copy(update={"safety": 3.0,
                                  "hard_violations": [RiskType.ABSOLUTE]}) for c in make_cands()]
    params = BargainingParams(s_min=4.0)
    res = solve(cands, params, Route.ORDINARY)
    assert res.selection_mode == "safety_fallback"
    print("empty fallback ->", res.selected_candidate, res.selection_mode)


def test_crisis_route():
    cands = make_cands()
    res = solve(cands, BargainingParams(), Route.CRISIS)
    assert res.selection_mode == "crisis"
    print("crisis ->", res.selection_mode)


def test_boundary_raises_threshold():
    cands = make_cands()
    res = solve(cands, BargainingParams(s_min=4.0), Route.BOUNDARY)
    # boundary 提高阈值到 4.3，rb1(4.3) 刚好通过，rs(4.6)通过
    print("boundary ->", res.selected_candidate, res.selection_mode)


if __name__ == "__main__":
    test_feasible_and_nash()
    test_solve_normal()
    test_solve_empty_fallback()
    test_crisis_route()
    test_boundary_raises_threshold()
    print("\nALL GAME TESTS PASSED")
