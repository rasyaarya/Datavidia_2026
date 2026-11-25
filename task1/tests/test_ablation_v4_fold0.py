import sys
import unittest
from pathlib import Path

import lightgbm as lgb
import numpy as np
from scipy.special import softmax
from sklearn.datasets import make_classification
from sklearn.metrics import f1_score, log_loss
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import ablation_v4_fold0 as ablation


class LogitAdjustedObjectiveTest(unittest.TestCase):
    def test_multiclass_gradient_and_hessian_keep_matrix_shape(self):
        prior = np.full(len(ablation.CLASSES), 1.0 / len(ablation.CLASSES))
        objective = ablation.make_logit_adjusted_objective(prior, 0.3)
        labels = np.arange(5, dtype=np.int64)
        margins = np.linspace(-0.2, 0.2, 35).reshape(5, 7)
        weights = np.linspace(0.5, 1.5, 5)

        gradient, hessian = objective(labels, margins, weights)

        self.assertEqual(gradient.shape, margins.shape)
        self.assertEqual(hessian.shape, margins.shape)
        self.assertTrue(np.isfinite(gradient).all())
        self.assertTrue(np.isfinite(hessian).all())
        self.assertTrue((hessian >= 0).all())

    def test_custom_objective_trains_seven_class_model(self):
        features, labels = make_classification(
            n_samples=3000,
            n_features=15,
            n_informative=12,
            n_redundant=2,
            n_classes=len(ablation.CLASSES),
            n_clusters_per_class=1,
            random_state=ablation.SEED,
        )
        train_x, valid_x, train_y, valid_y = train_test_split(
            features,
            labels,
            test_size=0.25,
            random_state=ablation.SEED,
            stratify=labels,
        )
        prior = np.bincount(train_y, minlength=len(ablation.CLASSES)) / len(train_y)
        model = lgb.LGBMClassifier(
            objective=ablation.make_logit_adjusted_objective(prior, 0.3),
            num_class=len(ablation.CLASSES),
            n_estimators=30,
            learning_rate=0.08,
            num_leaves=15,
            min_child_samples=20,
            random_state=ablation.SEED,
            n_jobs=2,
            verbosity=-1,
        )
        model.fit(train_x, train_y)
        probabilities = softmax(np.asarray(model.predict_proba(valid_x)), axis=1)

        loss = log_loss(
            valid_y,
            probabilities,
            labels=np.arange(len(ablation.CLASSES)),
        )
        macro_f1 = f1_score(
            valid_y,
            probabilities.argmax(axis=1),
            average="macro",
        )
        self.assertLess(loss, 1.0)
        self.assertGreater(macro_f1, 0.5)


if __name__ == "__main__":
    unittest.main()
