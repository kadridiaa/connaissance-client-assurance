import numpy as np

from connaissance.models import campaign_profit


def test_profit_peaks_after_last_churner_in_perfect_ranking():
    y = np.array([1, 1, 0, 0, 0])
    p = np.array([0.9, 0.8, 0.3, 0.2, 0.1])
    t = campaign_profit(y, p, value_saved=100, contact_cost=10, success_rate=0.5)
    # 2 résiliants touchés : 2 * 0.5 * 100 - 2 * 10 = 80, puis chaque contact en plus coûte 10.
    assert t.gain_net.tolist() == [40, 80, 70, 60, 50]
    assert int(t.loc[t.gain_net.idxmax(), "contactes"]) == 2


def test_random_scores_never_beat_perfect_ranking():
    rng = np.random.default_rng(0)
    y = rng.random(500) < 0.2
    best = campaign_profit(y, y.astype(float), 100, 10).gain_net.max()
    rand = campaign_profit(y, rng.random(500), 100, 10).gain_net.max()
    assert best >= rand
