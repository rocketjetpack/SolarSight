def test_package_imports():
    import solarsight
    from solarsight.models.unet import build_model

    assert callable(build_model)
