def fit_scene(scene):
    scene.setSceneRect(
        scene.itemsBoundingRect().adjusted(
            -20,
            -20,
            20,
            20,
        )
    )