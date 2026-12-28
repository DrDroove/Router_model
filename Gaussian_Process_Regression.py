
import numpy as np

from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import (
    RBF,
    Matern,
    ConstantKernel,
    WhiteKernel
)


class GaussianProcessBoundaryRegression:

    def __init__(
        self,
        kernel="matern",
        length_scale=1.0,
        alpha=1e-6,
        nu=2.5,
        n_restarts_optimizer=10
    ):
        self.kernel_type = kernel
        self.length_scale = length_scale
        self.alpha = alpha
        self.nu = nu
        self.n_restarts_optimizer = n_restarts_optimizer
        self.is_fitted_ = False

    def fit(self, boundary_points, dependent_axis=1):
        points = np.asarray(boundary_points, dtype=float)

        if points.ndim != 2 or points.shape[1] < 2:
            raise ValueError("Expected an (N, parameters) array.")

        self.n_parameters_ = points.shape[1]
        self.dependent_axis_ = dependent_axis % self.n_parameters_

        self.independent_axes_ = [
            i for i in range(self.n_parameters_)
            if i != self.dependent_axis_
        ]

        X = points[:, self.independent_axes_]
        y = points[:, self.dependent_axis_]

        self.training_X_ = X.copy()
        self.training_y_ = y.copy()

        # Normalize inputs.
        self.x_mean_ = X.mean(axis=0)
        self.x_scale_ = X.std(axis=0)
        self.x_scale_[self.x_scale_ == 0] = 1.0

        X_scaled = (X - self.x_mean_) / self.x_scale_

        self.y_mean_ = y.mean()
        self.y_scale_ = y.std()
        if self.y_scale_ == 0:
            self.y_scale_ = 1.0

        y_scaled = (y - self.y_mean_) / self.y_scale_

        if self.kernel_type == "rbf":
            base_kernel = RBF(length_scale=self.length_scale)

        elif self.kernel_type == "matern":
            base_kernel = Matern(
                length_scale=self.length_scale,
                nu=self.nu
            )

        else:
            raise ValueError("kernel must be 'rbf' or 'matern'.")

        kernel = (
            ConstantKernel(1.0, (1e-3, 1e3))
            * base_kernel
            + WhiteKernel(noise_level=1e-5)
        )

        self.model_ = GaussianProcessRegressor(
            kernel=kernel,
            alpha=self.alpha,
            normalize_y=False,
            n_restarts_optimizer=self.n_restarts_optimizer
        )

        self.model_.fit(X_scaled, y_scaled)

        self.n_samples_ = len(y)
        self.is_fitted_ = True

        return self

    def predict(self, independent_points, return_std=False):
        if not self.is_fitted_:
            raise RuntimeError("Fit the model first.")

        X = np.asarray(independent_points, dtype=float)

        if X.ndim == 1:
            if len(self.independent_axes_) == 1:
                X = X.reshape(-1, 1)
            else:
                X = X.reshape(1, -1)

        X = X.reshape(-1, len(self.independent_axes_))

        X_scaled = (X - self.x_mean_) / self.x_scale_

        if return_std:
            mean, std = self.model_.predict(
                X_scaled,
                return_std=True
            )

            return (
                mean * self.y_scale_ + self.y_mean_,
                std * self.y_scale_
            )

        prediction = self.model_.predict(X_scaled)

        return prediction * self.y_scale_ + self.y_mean_

    def get_info(self):
        if not self.is_fitted_:
            raise RuntimeError("Fit the model first.")

        # Predict the training boundary points
        X = self.training_X_
        predictions = self.predict(X)
        errors = predictions - self.training_y_

        return {
            "n_samples": self.n_samples_,
            "n_features": len(self.independent_axes_),
            "dependent_axis": self.dependent_axis_,
            "rmse": float(np.sqrt(np.mean(errors ** 2))),
            "mae": float(np.mean(np.abs(errors))),
            "max_error": float(np.max(np.abs(errors)))
        }


    def get_symbolic_expression(self, variable_names=None, simplify=False):
        """
        Return the symbolic expression of the fitted GPR posterior mean.

        The expression reproduces the fitted model's mean prediction.
        Supports RBF and Matérn kernels with nu = 0.5, 1.5, 2.5.
        """
        if not self.is_fitted_:
            raise RuntimeError("Fit the model first.")

        import sympy as sp
        from sklearn.gaussian_process.kernels import RBF, Matern

        n_features = len(self.independent_axes_)

        if variable_names is None:
            variable_names = [
                f"x{i}" for i in range(n_features)
            ]

        if len(variable_names) != n_features:
            raise ValueError(
                f"Expected {n_features} variable names, "
                f"got {len(variable_names)}."
            )

        variables = sp.symbols(" ".join(variable_names))

        if n_features == 1:
            variables = (variables,)

        # Extract the optimized signal kernel:
        # ConstantKernel * (RBF or Matern) + WhiteKernel
        signal_kernel = self.model_.kernel_.k1
        amplitude = float(signal_kernel.k1.constant_value)
        base_kernel = signal_kernel.k2

        if not isinstance(base_kernel, (RBF, Matern)):
            raise NotImplementedError(
                f"Unsupported kernel: {type(base_kernel).__name__}"
            )

        length_scale = np.asarray(
            base_kernel.length_scale,
            dtype=float
        )

        if length_scale.ndim == 0:
            length_scale = np.full(
                n_features,
                float(length_scale)
            )

        if len(length_scale) != n_features:
            raise ValueError("Unexpected length_scale dimensions.")

        # Transform symbolic inputs into the normalized coordinates
        # used during model fitting.
        normalized_variables = [
            (
                variables[j] - sp.Float(self.x_mean_[j])
            ) / sp.Float(self.x_scale_[j])
            for j in range(n_features)
        ]

        X_train = self.model_.X_train_
        weights = self.model_.alpha_

        # The target was centered and scaled before fitting.
        expression = sp.Float(self.y_mean_)

        for i in range(len(X_train)):

            distance_squared = sum(
                (
                    (
                        normalized_variables[j]
                        - sp.Float(X_train[i, j])
                    ) / sp.Float(length_scale[j])
                ) ** 2
                for j in range(n_features)
            )

            distance = sp.sqrt(distance_squared)

            # NOTE: sklearn's Matern class inherits from RBF, so the
            # Matern check must come first. Otherwise Matern is silently
            # treated as an RBF kernel.
            if isinstance(base_kernel, Matern):
                nu = float(base_kernel.nu)

                if np.isclose(nu, 0.5):
                    kernel_value = sp.exp(-distance)

                elif np.isclose(nu, 1.5):
                    kernel_value = (
                        1 + sp.sqrt(3) * distance
                    ) * sp.exp(
                        -sp.sqrt(3) * distance
                    )

                elif np.isclose(nu, 2.5):
                    kernel_value = (
                        1
                        + sp.sqrt(5) * distance
                        + sp.Rational(5, 3) * distance_squared
                    ) * sp.exp(
                        -sp.sqrt(5) * distance
                    )

                else:
                    raise NotImplementedError(
                        "Symbolic Matérn kernel currently supports "
                        "nu = 0.5, 1.5, 2.5."
                    )

            elif isinstance(base_kernel, RBF):
                kernel_value = sp.exp(
                    -distance_squared / 2
                )

            else:
                raise NotImplementedError(
                    f"Unsupported kernel: {type(base_kernel).__name__}"
                )

            expression += (
                sp.Float(self.y_scale_)
                * sp.Float(amplitude)
                * sp.Float(weights[i])
                * kernel_value
            )

        if simplify:
            expression = sp.simplify(expression)

        return expression
