import joblib
import numpy as np

class ModelGate:
    def __init__(self, model_path: str, calibrator_path: str):
        self.model_obj = joblib.load(model_path)
        self.cal_obj = joblib.load(calibrator_path)

        # 你之前遇到的 joblib 里包 dict 的情况，这里兼容
        if isinstance(self.model_obj, dict) and "model" in self.model_obj:
            self.model = self.model_obj["model"]
        else:
            self.model = self.model_obj

        if isinstance(self.cal_obj, dict) and "calibrator" in self.cal_obj:
            self.cal = self.cal_obj["calibrator"]
        else:
            self.cal = self.cal_obj

    def predict_p_cal(self, X_row) -> float:
        p_raw = float(self.model.predict_proba(X_row)[:, 1][0])
        # IsotonicRegression: predict(x)
        p_cal = float(self.cal.predict(np.array([p_raw]))[0])
        # clip
        return max(0.0, min(1.0, p_cal))

    def compute_wave_prob(self, p_up: float, p_down: float):
        p_wave = min(1.0, p_up + p_down)
        return p_wave

    def allow_trade(self, p_wave: float, ci_width: float, n_samples: int, min_p_wave: float, max_ci_width: float, min_samples: int) -> bool:
        if n_samples < min_samples:
            return False
        if p_wave < min_p_wave:
            return False
        if ci_width > max_ci_width:
            return False
        return True
