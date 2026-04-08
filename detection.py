import numpy as np

try:
    from keras.models import model_from_json
except ImportError:
    from tensorflow.keras.models import model_from_json


class AccidentDetectionModel:

    class_nums = ["Accident", "No Accident"]

    def __init__(self, model_json_file, model_weights_file):
        with open(model_json_file, "r") as f:
            self.model = model_from_json(f.read())
        self.model.load_weights(model_weights_file)
        # make_predict_function() is TF1-only — not needed in TF2/Keras 2+

    def predict_accident(self, img):
        preds = self.model.predict(img, verbose=0)
        class_idx = int(np.argmax(preds[0]))
        return self.class_nums[class_idx], preds
