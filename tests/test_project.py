from src.mlops_project.data import load_data, validate_data


def test_data_loading():
    frame = load_data()
    assert len(frame) > 100
    assert "charges" in frame
    validate_data(frame)


def test_prediction_schema():
    from src.mlops_project.main import PredictionInput
    sample = PredictionInput(age=30, sex="male", bmi=28.0, children=1, smoker="no", region="northwest")
    assert sample.age == 30
