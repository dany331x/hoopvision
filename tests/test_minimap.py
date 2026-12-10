from hoopvision.minimap import CourtMinimap, MapPlayer


def test_render_shape_and_marker():
    minimap = CourtMinimap(width=460, height=300)
    image = minimap.render([MapPlayer(7, 26.4, 7.5, 0)], None)
    assert image.shape == (300, 460, 3)
    cyan = (image[:, :, 0] > 200) & (image[:, :, 1] > 150) & (image[:, :, 2] < 120)
    assert cyan.any()


def test_trails_are_kept_per_track():
    minimap = CourtMinimap(width=460, height=300, trail_length=4)
    for step in range(6):
        minimap.render([MapPlayer(3, 20.0 + step * 0.2, 7.5, 1)], None)
    assert len(minimap.trails[3]) == 4


def test_track_survives_a_short_miss():
    minimap = CourtMinimap(width=460, height=300)
    minimap.render([MapPlayer(1, 20.0, 7.5, 0)], None)
    minimap.render([], None)
    assert 1 in minimap.trails


def test_track_is_pruned_after_grace():
    minimap = CourtMinimap(width=460, height=300, trail_grace=2)
    minimap.render([MapPlayer(1, 20.0, 7.5, 0)], None)
    for _ in range(3):
        minimap.render([], None)
    assert 1 not in minimap.trails
