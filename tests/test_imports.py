def test_package_imports():
    import solarsight
    from solarsight.models.unet import build_model

    assert solarsight.__name__ == "solarsight"
    assert callable(build_model)
