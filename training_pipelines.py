"""Model construction shared by the analysis forms and background COV."""

import lightgbm as lgb
import numpy as np
from imblearn.over_sampling import ADASYN, SMOTE
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from sklearn.ensemble import (
    AdaBoostClassifier, AdaBoostRegressor, BaggingClassifier, BaggingRegressor,
    ExtraTreesClassifier, ExtraTreesRegressor, GradientBoostingClassifier, GradientBoostingRegressor,
    RandomForestClassifier, RandomForestRegressor, StackingClassifier, StackingRegressor,
    VotingClassifier, VotingRegressor,
)
from sklearn.gaussian_process import GaussianProcessClassifier, GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, RBF
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer, MaxAbsScaler, MinMaxScaler, Normalizer, PowerTransformer, RobustScaler, StandardScaler,
)
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from geochem_preprocessing import ComponentSelector
from spatial_lgbm import build_lgbm_classifier, configure_spatial_lgbm


class ModelOptionsError(ValueError):
    """The selected options cannot be used together."""


class ClassifierPipeline:
    def __init__(self, controls, *, component_indices=None, notify=None):
        self.controls = controls
        self.component_indices = component_indices
        self.notify = notify

    def torch_model(self, training_sample_train, *, planning=False):
        """ Сборка модели PyTorch"""

        import torch
        from torch import nn
        from skorch import NeuralNetClassifier
        from skorch.callbacks import EarlyStopping
        from skorch.dataset import ValidSplit
        from training_torch import DenseModel
        output_dim = 1

        epochs = self.controls.spinBox_epochs_torch.value()
        learning_rate = self.controls.doubleSpinBox_lr_torch.value()
        hidden_units = list(map(int, self.controls.lineEdit_layers_torch.text().split()))
        dropout_rate = self.controls.doubleSpinBox_dropout_torch.value()
        weight_decay = self.controls.doubleSpinBox_decay_torch.value()

        if self.controls.comboBox_activation_torch.currentText() == 'ReLU':
            activation_function = 'relu'
        elif self.controls.comboBox_activation_torch.currentText() == 'Sigmoid':
            activation_function = 'sigmoid'
        elif self.controls.comboBox_activation_torch.currentText() == 'Tanh':
            activation_function = 'tanh'

        if self.controls.comboBox_optimizer_torch.currentText() == 'Adam':
            optimizer = torch.optim.Adam
        elif self.controls.comboBox_optimizer_torch.currentText() == 'SGD':
            optimizer = torch.optim.SGD

        if self.controls.comboBox_loss_torch.currentText() == 'CrossEntropy':
            loss_function = nn.CrossEntropyLoss
            output_dim = 2
        elif self.controls.comboBox_loss_torch.currentText() == 'BCEWithLogitsLoss':
            loss_function = nn.BCEWithLogitsLoss
            output_dim = 1
        elif self.controls.comboBox_loss_torch.currentText() == 'BCELoss':
            loss_function = nn.BCELoss
            output_dim = 1

        patience = 0
        early_stopping_flag = False
        if self.controls.checkBox_estop_torch.isChecked():
            early_stopping_flag = True
            patience = self.controls.spinBox_stop_patience.value()

        early_stopping = EarlyStopping(
            monitor='valid_loss',
            patience=patience,
            threshold=1e-4,
            threshold_mode='rel',
            lower_is_better=True,
        )
        input_dim = training_sample_train.shape[1]
        if self.controls.checkBox_pca.isChecked():
            input_dim = self.controls.spinBox_pca.value()
        if planning:
            return None, ''
        model = DenseModel(input_dim, output_dim, hidden_units, dropout_rate, activation_function)

        if loss_function is nn.CrossEntropyLoss:
            estimator = NeuralNetClassifier
        else:
            from skorch import NeuralNetBinaryClassifier
            estimator = NeuralNetBinaryClassifier
            if loss_function is nn.BCELoss:
                model.model.append(nn.Sigmoid())

        model_class = estimator(
            model,
            max_epochs=epochs,
            lr=learning_rate,
            optimizer=optimizer,
            criterion=loss_function,
            optimizer__weight_decay=weight_decay,
            iterator_train__batch_size=32,
            callbacks=[early_stopping] if early_stopping_flag else None,
            train_split=ValidSplit(cv=5),
            verbose=0
        )

        text_model = '*** TORCH NN *** \n' + 'learning_rate: ' + str(learning_rate) + '\nhidden units: ' + str(
            hidden_units) + '\nweight decay: ' + str(weight_decay) + '\ndropout rate: ' + str(dropout_rate) + \
                     '\nactivation_func: ' + activation_function + '\noptimizer: ' + \
                     self.controls.comboBox_optimizer_torch.currentText() + '\ncriterion: ' + \
                     self.controls.comboBox_loss_torch.currentText() + '\nepochs: ' + str(epochs)

        return model_class, text_model

    def choose(self, model, training_sample_train, *, planning=False):
        """ Выбор модели классификатора """
        if model == 'MLPC':
            model_class = MLPClassifier(
                hidden_layer_sizes=tuple(map(int, self.controls.lineEdit_layer_mlp.text().split())),
                activation=self.controls.comboBox_activation_mlp.currentText(),
                solver=self.controls.comboBox_solvar_mlp.currentText(),
                alpha=self.controls.doubleSpinBox_alpha_mlp.value(),
                learning_rate_init=self.controls.doubleSpinBox_lr_mlp.value(),
                max_iter=self.controls.spinBox_max_iter.value(),
                early_stopping=self.controls.checkBox_e_stop_mlp.isChecked(),
                validation_fraction=self.controls.doubleSpinBox_valid_mlp.value(),
                random_state=0
            )
            text_model = (f'**MLP**: \nhidden_layer_sizes: '
                          f'({",".join(map(str, tuple(map(int, self.controls.lineEdit_layer_mlp.text().split()))))}), '
                          f'\nactivation: {self.controls.comboBox_activation_mlp.currentText()}, '
                          f'\nsolver: {self.controls.comboBox_solvar_mlp.currentText()}, '
                          f'\nalpha: {round(self.controls.doubleSpinBox_alpha_mlp.value(), 5)}, '
                          f'\nlearning_rate: {round(self.controls.doubleSpinBox_lr_mlp.value(), 5)}, '
                          f'\n{"early stopping, " if self.controls.checkBox_e_stop_mlp.isChecked() else ""}'
                          f'\nvalidation_fraction: {round(self.controls.doubleSpinBox_valid_mlp.value(), 2)}, ')

        elif model == 'KNNC':
            n_knn = self.controls.spinBox_neighbors.value()
            weights_knn = 'distance' if self.controls.checkBox_knn_weights.isChecked() else 'uniform'
            model_class = KNeighborsClassifier(n_neighbors=n_knn, weights=weights_knn, algorithm='auto')
            text_model = f'**KNN**: \nn_neighbors: {n_knn}, \nweights: {weights_knn}, '
        elif model == 'GBC':
            est = self.controls.spinBox_n_estimators.value()
            l_rate = self.controls.doubleSpinBox_learning_rate.value()
            model_class = GradientBoostingClassifier(n_estimators=est, learning_rate=l_rate, random_state=0)
            text_model = f'**GBC**: \nn estimators: {round(est, 2)}, \nlearning rate: {round(l_rate, 2)}, '
        elif model == 'G-NB':
            model_class = GaussianNB(var_smoothing=10 ** (-self.controls.spinBox_gnb_var_smooth.value()))
            text_model = f'**G-NB**: \nvar smoothing: 1E-{str(self.controls.spinBox_gnb_var_smooth.value())}, '
            # model_class = CategoricalNB()
            # text_model = f'**C-CB**:, '
        elif model == 'DTC':
            spl = 'random' if self.controls.checkBox_splitter_rnd.isChecked() else 'best'
            model_class = DecisionTreeClassifier(splitter=spl, random_state=0)
            text_model = f'**DTC**: \nsplitter: {spl}, '
        elif model == 'RFC':
            model_class = RandomForestClassifier(n_estimators=self.controls.spinBox_rfc_n.value(), class_weight='balanced',
                                                 bootstrap=True, oob_score=True, random_state=0, n_jobs=-1)
            text_model = f'**RFC**: \nn estimators: {self.controls.spinBox_rfc_n.value()}, '

        elif model == 'ABC':
            model_class = AdaBoostClassifier(n_estimators=self.controls.spinBox_rfc_n.value(), random_state=0)
            text_model = f'**ABC**: \nn estimators: {self.controls.spinBox_rfc_n.value()}, '

        elif model == 'ETC':
            model_class = ExtraTreesClassifier(n_estimators=self.controls.spinBox_rfc_n.value(), class_weight='balanced', bootstrap=True, oob_score=True, random_state=0, n_jobs=-1)
            text_model = f'**ETC**: \nn estimators: {self.controls.spinBox_rfc_n.value()}, '

        elif model == 'GPC':
            gpc_kernel_width = self.controls.doubleSpinBox_gpc_wigth.value()
            gpc_kernel_scale = self.controls.doubleSpinBox_gpc_scale.value()
            n_restart_optimization = self.controls.spinBox_gpc_n_restart.value()
            multi_class = self.controls.comboBox_gpc_multi.currentText()
            kernel = gpc_kernel_scale * RBF(gpc_kernel_width)
            model_class = GaussianProcessClassifier(
                kernel=kernel,
                n_restarts_optimizer=n_restart_optimization,
                random_state=0,
                multi_class=multi_class,
                n_jobs=-1
            )
            text_model = (f'**GPC**: \nwidth kernal: {round(gpc_kernel_width, 2)}, \nscale kernal: {round(gpc_kernel_scale, 2)}, '
                          f'\nn restart: {n_restart_optimization}, \nmulti_class: {multi_class} ,')

        elif model == 'QDA':
            model_class = QuadraticDiscriminantAnalysis(reg_param=self.controls.doubleSpinBox_qda_reg_param.value())
            text_model = f'**QDA**: \nreg_param: {round(self.controls.doubleSpinBox_qda_reg_param.value(), 2)}, '

        elif model == 'SVC':
            model_class = SVC(kernel=self.controls.comboBox_svr_kernel.currentText(), probability=True,
                              C=self.controls.doubleSpinBox_svr_c.value(), random_state=0, class_weight='balanced')
            text_model = (f'**SVC**: \nkernel: {self.controls.comboBox_svr_kernel.currentText()}, '
                          f'\nC: {round(self.controls.doubleSpinBox_svr_c.value(), 2)}, ')
        # elif model == 'XGB':
        #     model_class = XGBClassifier(objective='binary:logistic', min_child_weight=1, n_estimators=self.controls.spinBox_xgb_estim.value(),
        #                                 learning_rate=0.01, max_depth=10, random_state=0)
        #     print('XGB CHOSEN')
        #     text_model = f'**XGB**: \nn estimators: {self.controls.spinBox_xgb_estim.value()}, '

        elif model == 'LGBM':
            model_class, text_model = build_lgbm_classifier(self.controls)

        elif model == 'TORCH':
            model_class, text_model = self.torch_model(training_sample_train, planning=planning)

        else:
            model_class = QuadraticDiscriminantAnalysis()
            text_model = ''

        return model_class, text_model

    def ensemble(self, training_sample, *, planning=False):
        """ Построить модель стекинга """

        estimators, list_model = [], []

        if self.controls.checkBox_stv_mlpc.isChecked():
            mlpc = MLPClassifier(
                hidden_layer_sizes=tuple(map(int, self.controls.lineEdit_layer_mlp.text().split())),
                activation=self.controls.comboBox_activation_mlp.currentText(),
                solver=self.controls.comboBox_solvar_mlp.currentText(),
                alpha=self.controls.doubleSpinBox_alpha_mlp.value(),
                max_iter=self.controls.spinBox_max_iter.value(),
                early_stopping=self.controls.checkBox_e_stop_mlp.isChecked(),
                validation_fraction=self.controls.doubleSpinBox_valid_mlp.value(),
                random_state=0
            )
            estimators.append(('mlpc', mlpc))
            list_model.append('mlpc')

        if self.controls.checkBox_stv_knnc.isChecked():
            n_knn = self.controls.spinBox_neighbors.value()
            weights_knn = 'distance' if self.controls.checkBox_knn_weights.isChecked() else 'uniform'
            knnc = KNeighborsClassifier(n_neighbors=n_knn, weights=weights_knn, algorithm='auto')
            estimators.append(('knnc', knnc))
            list_model.append('knnc')

        if self.controls.checkBox_stv_gbc.isChecked():
            est = self.controls.spinBox_n_estimators.value()
            l_rate = self.controls.doubleSpinBox_learning_rate.value()
            gbc = GradientBoostingClassifier(n_estimators=est, learning_rate=l_rate, random_state=0)
            estimators.append(('gbc', gbc))
            list_model.append('gbc')

        if self.controls.checkBox_stv_gnb.isChecked():
            gnb = GaussianNB(var_smoothing=10 ** (-self.controls.spinBox_gnb_var_smooth.value()))
            estimators.append(('gnb', gnb))
            list_model.append('gnb')

        if self.controls.checkBox_stv_dtc.isChecked():
            spl = 'random' if self.controls.checkBox_splitter_rnd.isChecked() else 'best'
            dtc = DecisionTreeClassifier(splitter=spl, random_state=0)
            estimators.append(('dtc', dtc))
            list_model.append('dtc')

        if self.controls.checkBox_stv_rfc.isChecked():
            rfc = RandomForestClassifier(n_estimators=self.controls.spinBox_rfc_n.value(), class_weight='balanced',
                                         bootstrap=True, oob_score=True, random_state=0, n_jobs=-1)
            estimators.append(('rfc', rfc))
            list_model.append('rfc')
        if self.controls.checkBox_stv_abc.isChecked():
            abc = AdaBoostClassifier(n_estimators=self.controls.spinBox_rfc_n.value(), random_state=0)
            estimators.append(('abc', abc))
            list_model.append('abc')
        if self.controls.checkBox_stv_etc.isChecked():
            etc = ExtraTreesClassifier(n_estimators=self.controls.spinBox_rfc_n.value(), class_weight='balanced', bootstrap=True, oob_score=True, random_state=0, n_jobs=-1)
            estimators.append(('etc', etc))
            list_model.append('etc')

        if self.controls.checkBox_stv_gpc.isChecked():
            gpc_kernel_width = self.controls.doubleSpinBox_gpc_wigth.value()
            gpc_kernel_scale = self.controls.doubleSpinBox_gpc_scale.value()
            n_restart_optimization = self.controls.spinBox_gpc_n_restart.value()
            multi_class = self.controls.comboBox_gpc_multi.currentText()
            kernel = gpc_kernel_scale * RBF(gpc_kernel_width)
            gpc = GaussianProcessClassifier(
                kernel=kernel,
                n_restarts_optimizer=n_restart_optimization,
                random_state=0,
                multi_class=multi_class,
                n_jobs=-1
            )
            estimators.append(('gpc', gpc))
            list_model.append('gpc')

        if self.controls.checkBox_stv_qda.isChecked():
            qda = QuadraticDiscriminantAnalysis(reg_param=self.controls.doubleSpinBox_qda_reg_param.value())
            estimators.append(('qda', qda))
            list_model.append('qda')
        if self.controls.checkBox_stv_svc.isChecked():
            svc = SVC(kernel=self.controls.comboBox_svr_kernel.currentText(),
                      probability=True, C=self.controls.doubleSpinBox_svr_c.value(), random_state=0, class_weight='balanced')
            estimators.append(('svc', svc))
            list_model.append('svc')

        final_model, final_text_model = self.choose(self.controls.buttonGroup.checkedButton().text(), training_sample, planning=planning)

        list_model_text = ', '.join(list_model)
        if self.controls.buttonGroup_stack_vote.checkedButton().text() == 'Voting':
            # hard_voting = 'hard' if self.controls.checkBox_voting_hard.isChecked() else 'soft'
            model_class = VotingClassifier(estimators=estimators, voting='soft', n_jobs=-1)
            text_model = f'**Voting**: -soft-\n({list_model_text})\n'
            model_name = 'VOT'
        else:
            model_class = StackingClassifier(estimators=estimators, final_estimator=final_model, n_jobs=-1)
            text_model = f'**Stacking**:\nFinal estimator: {final_text_model}\n({list_model_text})\n'
            model_name = 'STACK'
        return model_class, text_model, model_name

    def build(self, markup_train, training_sample_train, *, planning=False):
        selected_model = self.controls.buttonGroup.checkedButton().text()
        spatial_enabled = selected_model == 'LGBM' and self.controls.doubleSpinBox_lgbm_spatial_loss.value() > 0
        if spatial_enabled and any((self.controls.checkBox_stack_vote.isChecked(), self.controls.checkBox_baggig.isChecked(),
                                    self.controls.checkBox_calibr.isChecked())):
            message = 'Spatial loss доступен для отдельной модели LGBM без калибровки.'
            raise ModelOptionsError(message)
        pipe_steps = []
        text_scaler = ''

        # Нормализация данных

        if self.controls.checkBox_log.isChecked():
            log_transformer = FunctionTransformer(np.log10, validate=True)
            pipe_steps.append(('log10', log_transformer))
            text_scaler += '\nLog10'
        if self.controls.checkBox_power_trans.isChecked():
            power_t = PowerTransformer(method='yeo-johnson', standardize=True)
            pipe_steps.append(('power_t', power_t))
            text_scaler += '\nYeo–Johnson до StandardScaler (standardize=True)'
        if self.component_indices is not None and self.controls.checkBox_norm_l1_all.isChecked():
            indices, selected = self.component_indices()
            pipe_steps.append(('norm_l1_all', Normalizer(norm='l1')))
            pipe_steps.append(('select_components', ComponentSelector(indices)))
            text_scaler += '\nNormalizer(l1) по всем компонентам; выбраны: ' + ', '.join(selected)
        elif self.controls.checkBox_norm_l1.isChecked():
            norm_l1 = Normalizer(norm='l1')
            pipe_steps.append(('norm_l1', norm_l1))
            text_scaler += '\nNormalizer(l1) по выбранным компонентам'
        if self.controls.checkBox_stdscaler.isChecked():
            std_scaler = StandardScaler()
            pipe_steps.append(('std_scaler', std_scaler))
            text_scaler += '\nStandardScaler'
        if self.controls.checkBox_power_trans_after.isChecked():
            power_after = PowerTransformer(method='yeo-johnson', standardize=True)
            pipe_steps.append(('power_t_after', power_after))
            text_scaler += '\nYeo–Johnson после StandardScaler (standardize=True)'
        if self.controls.checkBox_robscaler.isChecked():
            robust_scaler = RobustScaler()
            pipe_steps.append(('robust_scaler', robust_scaler))
            text_scaler += '\nRobustScaler'
        if self.controls.checkBox_mnmxscaler.isChecked():
            minmax_scaler = MinMaxScaler()
            pipe_steps.append(('minmax_scaler', minmax_scaler))
            text_scaler += '\nMinMaxScaler'
        if self.controls.checkBox_mxabsscaler.isChecked():
            maxabs_scaler = MaxAbsScaler()
            pipe_steps.append(('maxabs_scaler', maxabs_scaler))
            text_scaler += '\nMaxAbsScaler'
        text_over_sample = ''
        if self.controls.checkBox_smote.isChecked():
            text_over_sample = '\nSMOTE'
            if not planning:
                smote = SMOTE(random_state=0)
                training_sample_train, markup_train = smote.fit_resample(training_sample_train, markup_train)
        if self.controls.checkBox_adasyn.isChecked():
            text_over_sample = '\nADASYN'
            if not planning:
                try:
                    adasyn = ADASYN(random_state=0)
                    training_sample_train, markup_train = adasyn.fit_resample(training_sample_train, markup_train)
                except ValueError:
                    if self.notify:
                        self.notify('Невозможно применить ADASYN c n_neighbors=5, значение уменьшено до n_neighbors=3', 'red')
                    adasyn = ADASYN(random_state=0, n_neighbors=3)
                    training_sample_train, markup_train = adasyn.fit_resample(training_sample_train, markup_train)
        if self.controls.checkBox_pca.isChecked():
            n_comp = 'mle' if self.controls.checkBox_pca_mle.isChecked() else self.controls.spinBox_pca.value()
            pca = PCA(n_components=n_comp, random_state=0, svd_solver='auto')
            pipe_steps.append(('pca', pca))
        text_pca = f'\nPCA: n_components={n_comp}' if self.controls.checkBox_pca.isChecked() else ''
        model_sample = training_sample_train
        if self.component_indices is not None and self.controls.checkBox_norm_l1_all.isChecked():
            model_sample = np.asarray(training_sample_train)[:, indices]
        if self.controls.checkBox_stack_vote.isChecked():
            model_class, text_model, model_name = self.ensemble(model_sample, planning=planning)
        else:
            model_name = selected_model
            model_class, text_model = self.choose(model_name, model_sample, planning=planning)
            if spatial_enabled:
                model_class, text_spatial = configure_spatial_lgbm(model_class, self.controls)
                text_model += text_spatial
        if self.controls.checkBox_baggig.isChecked():
            model_class = BaggingClassifier(estimator=model_class, n_estimators=self.controls.spinBox_bagging.value(),
                                            random_state=0, n_jobs=-1)
        bagging_text = f'\nBagging: n_estimators={self.controls.spinBox_bagging.value()}' if self.controls.checkBox_baggig.isChecked() else ''
        text_model += text_scaler
        text_model += text_pca
        text_model += text_over_sample
        text_model += bagging_text
        pipe_steps.append(('model', model_class))
        pipe = Pipeline(pipe_steps)
        if self.controls.checkBox_calibr.isChecked():
            kf = StratifiedKFold(n_splits=self.controls.spinBox_n_cross_val.value(), shuffle=True, random_state=0)

            pipe = CalibratedClassifierCV(
                estimator=pipe,
                cv=kf,
                method=self.controls.comboBox_calibr_method.currentText(),
                n_jobs=-1
            )
            text_model += f'\ncalibration: method={self.controls.comboBox_calibr_method.currentText()}'
        return markup_train, model_class, model_name, pipe, text_model, training_sample_train


class RegressionPipeline:
    def __init__(self, controls):
        self.controls = controls

    def torch_model(self, training_sample_train, *, input_dim=None, planning=False):
        """ Сбор модели PyTorch """

        import torch
        from torch import nn
        from skorch import NeuralNetRegressor
        from skorch.callbacks import EarlyStopping
        from skorch.dataset import ValidSplit
        from training_torch import DenseModel
        output_dim = 1

        epochs = self.controls.spinBox_epochs_torch.value()
        learning_rate = self.controls.doubleSpinBox_lr_torch.value()
        hidden_units = list(map(int, self.controls.lineEdit_layers_torch.text().split()))
        dropout_rate = self.controls.doubleSpinBox_dropout_torch.value()
        weight_decay = self.controls.doubleSpinBox_decay_torch.value()

        if self.controls.comboBox_activation_torch.currentText() == 'ReLU':
            activation_function = 'relu'
        elif self.controls.comboBox_activation_torch.currentText() == 'Sigmoid':
            activation_function = 'sigmoid'
        elif self.controls.comboBox_activation_torch.currentText() == 'Tanh':
            activation_function = 'tanh'

        if self.controls.comboBox_optimizer_torch.currentText() == 'Adam':
            optimizer = torch.optim.Adam
        elif self.controls.comboBox_optimizer_torch.currentText() == 'SGD':
            optimizer = torch.optim.SGD

        if self.controls.comboBox_loss_torch.currentText() == 'MSE':
            loss_function = nn.MSELoss
        elif self.controls.comboBox_loss_torch.currentText() == 'MAE':
            loss_function = nn.L1Loss
        elif self.controls.comboBox_loss_torch.currentText() == 'HuberLoss':
            loss_function = nn.HuberLoss
        elif self.controls.comboBox_loss_torch.currentText() == 'SmoothL1Loss':
            loss_function = nn.SmoothL1Loss

        patience = 0
        early_stopping_flag = False
        if self.controls.checkBox_estop_torch.isChecked():
            early_stopping_flag = True
            patience = self.controls.spinBox_stop_patience.value()

        early_stopping = EarlyStopping(
            monitor='valid_loss',
            patience=patience,
            threshold=1e-4,
            threshold_mode='rel',
            lower_is_better=True,
        )
        if input_dim is None:
            input_dim = np.asarray(training_sample_train).shape[1]
            if self.controls.checkBox_pca.isChecked():
                input_dim = self.controls.spinBox_pca.value()
                if self.controls.checkBox_pca_mle.isChecked() and not planning:
                    input_dim = PCA(n_components='mle', random_state=0).fit(training_sample_train).n_components_

        if planning:
            return None, ''
        model = DenseModel(input_dim, output_dim, hidden_units, dropout_rate, activation_function)

        model_class = NeuralNetRegressor(
            model,
            max_epochs=epochs,
            lr=learning_rate,
            optimizer=optimizer,
            criterion=loss_function,
            optimizer__weight_decay=weight_decay,
            iterator_train__batch_size=32,
            callbacks=[early_stopping] if early_stopping_flag else None,
            train_split=ValidSplit(cv=5),
            verbose=0
        )

        text_model = '*** TORCH NN *** \n' + 'learning_rate: ' + str(learning_rate) + '\nhidden units: ' + str(
            hidden_units) + '\nweight decay: ' + str(weight_decay) + '\ndropout rate: ' + str(dropout_rate) + \
                     '\nactivation_func: ' + activation_function + '\noptimizer: ' + \
                     self.controls.comboBox_optimizer_torch.currentText() + '\ncriterion: ' + \
                     self.controls.comboBox_loss_torch.currentText() + '\nepochs: ' + str(epochs)

        return model_class, text_model

    def choose(self, model, x_train, *, planning=False):
        """ Выбор модели регрессии """
        if model == 'MLPR':
            model_reg = MLPRegressor(
                hidden_layer_sizes=tuple(map(int, self.controls.lineEdit_layer_mlp.text().split())),
                activation=self.controls.comboBox_activation_mlp.currentText(),
                solver=self.controls.comboBox_solvar_mlp.currentText(),
                alpha=self.controls.doubleSpinBox_alpha_mlp.value(),
                learning_rate_init=self.controls.doubleSpinBox_lr_mlp.value(),
                max_iter=5000,
                early_stopping=self.controls.checkBox_e_stop_mlp.isChecked(),
                validation_fraction=self.controls.doubleSpinBox_valid_mlp.value(),
                random_state=0
            )
            text_model = (
                f'**MLPR**: \n'
                f'hidden_layer_sizes: ({",".join(map(str, tuple(map(int, self.controls.lineEdit_layer_mlp.text().split()))))}), '
                f'\nactivation: {self.controls.comboBox_activation_mlp.currentText()}, '
                f'\nsolver: {self.controls.comboBox_solvar_mlp.currentText()}, '
                f'\nalpha: {round(self.controls.doubleSpinBox_alpha_mlp.value(), 2)}, '
                f'\nlearning_rate: {round(self.controls.doubleSpinBox_lr_mlp.value(), 2)}'
                f'\n{"early stopping, " if self.controls.checkBox_e_stop_mlp.isChecked() else ""}'
                f'\nvalidation_fraction: {round(self.controls.doubleSpinBox_valid_mlp.value(), 2)}'
            )

        elif model == 'KNNR':
            n_knn = self.controls.spinBox_neighbors.value()
            weights_knn = 'distance' if self.controls.checkBox_knn_weights.isChecked() else 'uniform'
            model_reg = KNeighborsRegressor(n_neighbors=n_knn, weights=weights_knn, algorithm='auto')
            text_model = f'**KNNR**: \nn_neighbors: {n_knn}, \nweights: {weights_knn}, '

        elif model == 'GBR':
            est = self.controls.spinBox_n_estimators_gbr.value()
            l_rate = self.controls.doubleSpinBox_learning_rate_gbr.value()
            model_reg = GradientBoostingRegressor(n_estimators=est,
                                                  learning_rate=l_rate,
                                                  max_depth=self.controls.spinBox_depth_gbr.value(),
                                                  min_samples_split=self.controls.spinBox_min_sample_split_gbr.value(),
                                                  min_samples_leaf=self.controls.spinBox_min_sample_leaf_gbr.value(),
                                                  subsample=self.controls.doubleSpinBox_subsample_gbr.value(),
                                                  random_state=0)
            text_model = f'**GBR**: \nn estimators: {round(est, 2)}, \nlearning rate: {round(l_rate, 2)}, ' \
                         f'max_depth: {self.controls.spinBox_depth_gbr.value()}, \nmin_samples_split: ' \
                         f'{self.controls.spinBox_min_sample_split_gbr.value()}, \nmin_samples_leaf: ' \
                         f'{self.controls.spinBox_min_sample_leaf_gbr.value()} \nsubsample: ' \
                         f'{round(self.controls.doubleSpinBox_subsample_gbr.value(), 2)}, '

        elif model == 'LR':
            model_reg = LinearRegression(fit_intercept=self.controls.checkBox_fit_intercept.isChecked())
            text_model = f'**LR**: \nfit_intercept: {"on" if self.controls.checkBox_fit_intercept.isChecked() else "off"}, '

        elif model == 'DTR':
            spl = 'random' if self.controls.checkBox_splitter_rnd.isChecked() else 'best'
            model_reg = DecisionTreeRegressor(splitter=spl, random_state=0)
            text_model = f'**DTR**: \nsplitter: {spl}, '

        elif model == 'RFR':
            model_reg = RandomForestRegressor(n_estimators=self.controls.spinBox_rfr_n.value(),
                                              max_depth=self.controls.spinBox_depth_rfr.value(),
                                              min_samples_split=self.controls.spinBox_min_sample_split.value(),
                                              min_samples_leaf=self.controls.spinBox_min_sample_leaf.value(),
                                              max_features=self.controls.comboBox_max_features_rfr.currentText(),
                                              oob_score=True, random_state=0, n_jobs=-1)
            text_model = f'**RFR**: \nn estimators: {self.controls.spinBox_rfr_n.value()}, ' \
                         f'\nmax_depth: {self.controls.spinBox_depth_rfr.value()},' \
                         f'\nmin_samples_split: {self.controls.spinBox_min_sample_split.value()}, ' \
                         f'\nmin_samples_leaf: {self.controls.spinBox_min_sample_leaf.value()}, ' \
                         f'\nmax_features: {self.controls.comboBox_max_features_rfr.currentText()}, '

        elif model == 'ABR':
            model_reg = AdaBoostRegressor(n_estimators=self.controls.spinBox_rfr_n.value(), random_state=0)
            text_model = f'**ABR**: \nn estimators: {self.controls.spinBox_rfr_n.value()}, '

        elif model == 'ETR':
            model_reg = ExtraTreesRegressor(n_estimators=self.controls.spinBox_rfr_n.value(), bootstrap=True, oob_score=True, random_state=0, n_jobs=-1)
            text_model = f'**ETR**: \nn estimators: {self.controls.spinBox_rfr_n.value()}, '

        elif model == 'GPR':
            constant = self.controls.doubleSpinBox_gpr_const.value()
            scale = self.controls.doubleSpinBox_gpr_scale.value()
            n_restart_optimization = self.controls.spinBox_gpr_n_restart.value()
            kernel = ConstantKernel(constant) * RBF(scale)
            model_reg = GaussianProcessRegressor(
                kernel=kernel,
                alpha=self.controls.doubleSpinBox_gpr_alpha.value(),
                n_restarts_optimizer=n_restart_optimization,
                random_state=0
                )
            text_model = (f'**GPR**: '
                          f'\nkernal: {kernel}, '
                          f'\nscale: {round(scale, 3)}, '
                          f'\nconstant: {round(constant, 3)}, '
                          f'\nn restart: {n_restart_optimization} ,')

        elif model == 'SVR':
            model_reg = SVR(kernel=self.controls.comboBox_svr_kernel.currentText(), C=self.controls.doubleSpinBox_svr_c.value(),
                            epsilon=self.controls.doubleSpinBox_epsilon_svr.value())
            text_model = (f'**SVR**: \nkernel: {self.controls.comboBox_svr_kernel.currentText()}, '
                          f'\nC: {round(self.controls.doubleSpinBox_svr_c.value(), 2)}, '
                          f'\nepsilon: {round(self.controls.doubleSpinBox_epsilon_svr.value(), 2)}')

        elif model == 'EN':
            model_reg = ElasticNet(
                alpha=self.controls.doubleSpinBox_alpha.value(),
                l1_ratio=self.controls.doubleSpinBox_l1_ratio.value(),
                random_state=0
            )
            text_model = (f'**EN**: \nalpha: {round(self.controls.doubleSpinBox_alpha.value(), 2)}, '
                          f'\nl1_ratio: {round(self.controls.doubleSpinBox_l1_ratio.value(), 2)}, ')

        elif model == 'LSS':
            model_reg = Lasso(alpha=self.controls.doubleSpinBox_alpha.value(), random_state=0)
            text_model = f'**LSS**: \nalpha: {round(self.controls.doubleSpinBox_alpha.value(), 2)}, '

        elif model == 'XGB':
            from xgboost import XGBRegressor
            model_reg = XGBRegressor(n_estimators=self.controls.spinBox_n_estimators_xgb.value(),
                                     learning_rate=self.controls.doubleSpinBox_learning_rate_xgb.value(),
                                     max_depth=self.controls.spinBox_depth_xgb.value(),
                                     alpha=self.controls.doubleSpinBox_alpha_xgb.value(), booster='gbtree', random_state=0)
            text_model = f'**XGB**: \nn estimators: {self.controls.spinBox_n_estimators_xgb.value()}, ' \
                         f'\nlearning_rate: {self.controls.doubleSpinBox_learning_rate_xgb.value()}, ' \
                         f'\nmax_depth: {self.controls.spinBox_depth_xgb.value()} \nalpha: {self.controls.doubleSpinBox_alpha_xgb.value()}'

        elif model == 'LGBM':
            model_reg = lgb.LGBMRegressor(
                objective='regression',
                verbosity=-1,
                boosting_type='gbdt',
                reg_alpha=self.controls.doubleSpinBox_l1_lgbm.value(),
                reg_lambda=self.controls.doubleSpinBox_l2_lgbm.value(),
                num_leaves=self.controls.spinBox_lgbm_num_leaves.value(),
                colsample_bytree=self.controls.doubleSpinBox_lgbm_feature.value(),
                subsample=self.controls.doubleSpinBox_lgbm_subsample.value(),
                subsample_freq=self.controls.spinBox_lgbm_sub_freq.value(),
                min_child_samples=self.controls.spinBox_lgbm_child.value(),
                learning_rate=self.controls.doubleSpinBox_lr_lgbm.value(),
                n_estimators=self.controls.spinBox_estim_lgbm.value(),
            )

            text_model = f'**LGBM**: \nlambda_1: {self.controls.doubleSpinBox_l1_lgbm.value()}, ' \
                         f'\nlambda_2: {self.controls.doubleSpinBox_l2_lgbm.value()}, ' \
                         f'\nnum_leaves: {self.controls.spinBox_lgbm_num_leaves.value()}, ' \
                         f'\nfeature_fraction: {self.controls.doubleSpinBox_lgbm_feature.value()}, ' \
                         f'\nsubsample: {self.controls.doubleSpinBox_lgbm_subsample.value()}, ' \
                         f'\nsubsample_freq: {self.controls.spinBox_lgbm_sub_freq.value()}, ' \
                         f'\nmin_child_samples: {self.controls.spinBox_lgbm_child.value()}, ' \
                         f'\nlearning_rate: {self.controls.doubleSpinBox_lr_lgbm.value()}, ' \
                         f'\nn_estimators: {self.controls.spinBox_estim_lgbm.value()}'
            model_reg, text_spatial = configure_spatial_lgbm(model_reg, self.controls)
            text_model += text_spatial

        elif model == 'TORCH':
            model_reg, text_model = self.torch_model(x_train, planning=planning)

        else:
            model_reg = QuadraticDiscriminantAnalysis()
            text_model = ''

        return model_reg, text_model

    def ensemble(self, x_train, *, planning=False):
        """ Построить модель стекинга """
        estimators, list_model = [], []

        if self.controls.checkBox_stv_mlpr.isChecked():
            mlpr = MLPRegressor(
                hidden_layer_sizes=tuple(map(int, self.controls.lineEdit_layer_mlp.text().split())),
                activation=self.controls.comboBox_activation_mlp.currentText(),
                solver=self.controls.comboBox_solvar_mlp.currentText(),
                alpha=self.controls.doubleSpinBox_alpha_mlp.value(),
                max_iter=5000,
                early_stopping=self.controls.checkBox_e_stop_mlp.isChecked(),
                validation_fraction=self.controls.doubleSpinBox_valid_mlp.value(),
                random_state=0
            )
            estimators.append(('mlpr', mlpr))
            list_model.append('mlpr')

        if self.controls.checkBox_stv_knnr.isChecked():
            n_knn = self.controls.spinBox_neighbors.value()
            weights_knn = 'distance' if self.controls.checkBox_knn_weights.isChecked() else 'uniform'
            knnr = KNeighborsRegressor(n_neighbors=n_knn, weights=weights_knn, algorithm='auto')
            estimators.append(('knnr', knnr))
            list_model.append('knnr')

        if self.controls.checkBox_stv_gbr.isChecked():
            est = self.controls.spinBox_n_estimators.value()
            l_rate = self.controls.doubleSpinBox_learning_rate.value()
            gbr = GradientBoostingRegressor(n_estimators=est, learning_rate=l_rate, random_state=0)
            estimators.append(('gbr', gbr))
            list_model.append('gbr')

        if self.controls.checkBox_stv_dtr.isChecked():
            spl = 'random' if self.controls.checkBox_splitter_rnd.isChecked() else 'best'
            dtr = DecisionTreeRegressor(splitter=spl, random_state=0)
            estimators.append(('dtr', dtr))
            list_model.append('dtr')

        if self.controls.checkBox_stv_rfr.isChecked():
            rfr = RandomForestRegressor(n_estimators=self.controls.spinBox_rfr_n.value(), oob_score=True, random_state=0, n_jobs=-1)
            estimators.append(('rfr', rfr))
            list_model.append('rfr')

        if self.controls.checkBox_stv_abr.isChecked():
            abr = AdaBoostRegressor(n_estimators=self.controls.spinBox_rfr_n.value(), random_state=0)
            estimators.append(('abr', abr))

        if self.controls.checkBox_stv_etr.isChecked():
            etr = ExtraTreesRegressor(n_estimators=self.controls.spinBox_rfr_n.value(), bootstrap=True, oob_score=True, random_state=0, n_jobs=-1)
            estimators.append(('etr', etr))
            list_model.append('etr')

        if self.controls.checkBox_stv_gpr.isChecked():
            gpc_kernel_width = self.controls.doubleSpinBox_gpc_wigth.value()
            gpc_kernel_scale = self.controls.doubleSpinBox_gpc_scale.value()
            n_restart_optimization = self.controls.spinBox_gpc_n_restart.value()
            kernel = gpc_kernel_scale * RBF(gpc_kernel_width)
            gpr = GaussianProcessRegressor(
                kernel=kernel,
                n_restarts_optimizer=n_restart_optimization,
                random_state=0
            )
            estimators.append(('gpr', gpr))
            list_model.append('gpr')

        if self.controls.checkBox_stv_svr.isChecked():
            svr = SVR(kernel=self.controls.comboBox_svr_kernel.currentText(),
                      C=self.controls.doubleSpinBox_svr_c.value())
            estimators.append(('svr', svr))
            list_model.append('svr')

        if self.controls.checkBox_stv_lr.isChecked():
            lr = LinearRegression(fit_intercept=self.controls.checkBox_fit_intercept.isChecked())
            estimators.append(('lr', lr))
            list_model.append('lr')

        if self.controls.checkBox_stv_en.isChecked():
            en = ElasticNet(
                alpha=self.controls.doubleSpinBox_alpha.value(),
                l1_ratio=self.controls.doubleSpinBox_l1_ratio.value(),
                random_state=0
            )
            estimators.append(('en', en))
            list_model.append('en')

        if self.controls.checkBox_stv_lasso.isChecked():
            lss = Lasso(alpha=self.controls.doubleSpinBox_alpha.value(), random_state=0)
            estimators.append(('lss', lss))
            list_model.append('lss')

        list_model_text = ', '.join(list_model)

        if self.controls.buttonGroup_stack_vote.checkedButton().text() == 'Voting':
            model_class = VotingRegressor(estimators=estimators, n_jobs=-1)
            text_model = f'**Voting**: \n({list_model_text})\n'
            model_name = 'VOT'
        else:
            final_name = self.controls.buttonGroup.checkedButton().text()
            if final_name == 'TORCH':
                final_model, final_text_model = self.torch_model(x_train, input_dim=len(estimators), planning=planning)
            else:
                final_model, final_text_model = self.choose(final_name, x_train, planning=planning)
            model_class = StackingRegressor(estimators=estimators, final_estimator=final_model, n_jobs=-1)
            text_model = f'**Stacking**:\nFinal estimator: {final_text_model}\n({list_model_text})\n'
            model_name = 'STACK'
        return model_class, text_model, model_name

    def build(self, x_train, *, planning=False):
        # Нормализация данных
        text_scaler = ''

        pipe_steps = []
        if self.controls.checkBox_stdscaler_reg.isChecked():
            std_scaler = StandardScaler()
            pipe_steps.append(('std_scaler', std_scaler))
            text_scaler += '\nStandardScaler'
        if self.controls.checkBox_robscaler_reg.isChecked():
            robust_scaler = RobustScaler()
            pipe_steps.append(('robust_scaler', robust_scaler))
            text_scaler += '\nRobustScaler'
        if self.controls.checkBox_mnmxscaler_reg.isChecked():
            minmax_scaler = MinMaxScaler()
            pipe_steps.append(('minmax_scaler', minmax_scaler))
            text_scaler += '\nMinMaxScaler'
        if self.controls.checkBox_mxabsscaler_reg.isChecked():
            maxabs_scaler = MaxAbsScaler()
            pipe_steps.append(('maxabs_scaler', maxabs_scaler))
            text_scaler += '\nMaxAbsScaler'

        if self.controls.checkBox_pca.isChecked():
            n_comp = 'mle' if self.controls.checkBox_pca_mle.isChecked() else self.controls.spinBox_pca.value()
            pca = PCA(n_components=n_comp, random_state=0)
            pipe_steps.append(('pca', pca))
        text_pca = f'\nPCA: n_components={n_comp}' if self.controls.checkBox_pca.isChecked() else ''

        selected_model = self.controls.buttonGroup.checkedButton().text()
        if (
            selected_model == 'LGBM'
            and self.controls.doubleSpinBox_lgbm_spatial_loss.value()
            and (self.controls.checkBox_stack_vote.isChecked() or self.controls.checkBox_baggig.isChecked())
        ):
            message = 'Spatial loss доступен при обучении отдельной модели LGBM.'
            raise ModelOptionsError(message)

        if self.controls.checkBox_stack_vote.isChecked():
            model_class, text_model, model_name = self.ensemble(x_train, planning=planning)
        else:
            model_name = selected_model
            model_class, text_model = self.choose(model_name, x_train, planning=planning)

        if self.controls.checkBox_baggig.isChecked():
            model_class = BaggingRegressor(estimator=model_class, n_estimators=self.controls.spinBox_bagging.value(),
                                            random_state=0, n_jobs=-1)
        bagging_text = f'\nBagging: n_estimators={self.controls.spinBox_bagging.value()}' if self.controls.checkBox_baggig.isChecked() else ''

        text_model += text_scaler
        text_model += text_pca
        text_model += bagging_text

        pipe_steps.append(('model', model_class))
        pipe = Pipeline(pipe_steps)
        return pipe, model_name, text_model


class _FrozenValue:
    def __init__(self, value):
        self._value = value

    def value(self):
        return self._value

    currentText = text = isChecked = value

    def checkedButton(self):
        return self


class FrozenControls:
    """The model builders need only scalar settings, independent of Qt."""

    def __init__(self, values):
        self.values = values

    def __getattr__(self, name):
        return _FrozenValue(self.values[name])


class _RecordingControl:
    def __init__(self, widget, name, values):
        self.widget = widget
        self.name = name
        self.values = values

    def __getattr__(self, method):
        def capture():
            value = getattr(self.widget, method)()
            if method == 'checkedButton':
                if value is None:
                    raise ModelOptionsError('Выберите модель.')
                self.values[self.name] = value.text()
            else:
                self.values[self.name] = value
            return value
        return capture


class _RecordingControls:
    def __init__(self, form):
        self.form = form
        self.values = {}

    def __getattr__(self, name):
        return _RecordingControl(getattr(self.form, name), name, self.values)


def capture_cov_settings(form, classification, feature_count):
    """Collect just the settings used by the chosen model and preprocessing."""
    controls = _RecordingControls(form)
    shape = np.empty((0, feature_count))
    if classification:
        _, _, model, _, description, _ = ClassifierPipeline(controls).build(np.empty(0), shape, planning=True)
    else:
        _, model, description = RegressionPipeline(controls).build(shape, planning=True)
    return controls.values, model, description
