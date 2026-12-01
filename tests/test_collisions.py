from warebot.simulation.collisions import CollisionCounter


def count(touching: dict[float, bool]) -> int:
    counter = CollisionCounter(pause=1.0)
    for time, contact in touching.items():
        counter.update(time, contact)
    return counter.count


def test_no_contact():
    assert count({0.0: False, 0.1: False}) == 0


def test_first_contact():
    assert count({0.0: False, 0.1: True}) == 1


def test_held_contact():
    assert count({step / 10: True for step in range(50)}) == 1


def test_short_break():
    assert count({0.0: True, 0.5: False, 0.9: True}) == 1


def test_new_contact():
    assert count({0.0: True, 0.5: False, 1.5: True}) == 2
