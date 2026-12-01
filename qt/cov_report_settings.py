"""Display the settings recorded with a COV report."""

from PyQt5 import QtCore, QtWidgets


MODEL_NAMES = {
    'ABC': 'AdaBoost', 'ABR': 'AdaBoost', 'DTC': 'Дерево решений', 'DTR': 'Дерево решений',
    'EN': 'Elastic Net', 'ETC': 'Extra Trees', 'ETR': 'Extra Trees', 'GBC': 'Градиентный бустинг',
    'GBR': 'Градиентный бустинг', 'G-NB': 'Наивный байесовский классификатор', 'GNB': 'Наивный байесовский классификатор',
    'GPC': 'Гауссовский процесс', 'GPR': 'Гауссовский процесс', 'KNNC': 'Ближайшие соседи', 'KNNR': 'Ближайшие соседи',
    'LGBM': 'LightGBM', 'LR': 'Линейная регрессия', 'LSS': 'Lasso', 'LASSO': 'Lasso',
    'MLPC': 'Многослойный перцептрон', 'MLPR': 'Многослойный перцептрон', 'QDA': 'Квадратичный дискриминантный анализ',
    'RFC': 'Случайный лес', 'RFR': 'Случайный лес', 'STACK': 'Стекинг', 'SVC': 'Метод опорных векторов',
    'SVR': 'Метод опорных векторов', 'TORCH': 'Нейросеть PyTorch', 'VOT': 'Голосование', 'XGB': 'XGBoost',
}

PREPROCESSING_LABELS = {
    'checkBox_log': 'Логарифмирование (Log10)',
    'checkBox_power_trans': 'Yeo–Johnson перед масштабированием',
    'checkBox_power_trans_after': 'Yeo–Johnson после StandardScaler',
    'checkBox_norm_l1': 'L1-нормализация выбранных признаков',
    'checkBox_norm_l1_all': 'L1-нормализация всех признаков',
    'checkBox_stdscaler': 'StandardScaler', 'checkBox_stdscaler_reg': 'StandardScaler',
    'checkBox_robscaler': 'RobustScaler', 'checkBox_robscaler_reg': 'RobustScaler',
    'checkBox_mnmxscaler': 'MinMaxScaler', 'checkBox_mnmxscaler_reg': 'MinMaxScaler',
    'checkBox_mxabsscaler': 'MaxAbsScaler', 'checkBox_mxabsscaler_reg': 'MaxAbsScaler',
    'checkBox_smote': 'Балансировка классов SMOTE', 'checkBox_adasyn': 'Балансировка классов ADASYN',
    'checkBox_pca': 'Снижение размерности PCA', 'checkBox_pca_mle': 'Выбор числа компонент PCA по MLE',
    'spinBox_pca': 'Число компонент PCA',
}

ENSEMBLE_LABELS = {
    'checkBox_stack_vote': 'Стекинг или голосование', 'buttonGroup_stack_vote': 'Тип ансамбля',
    'checkBox_baggig': 'Бэггинг', 'spinBox_bagging': 'Число моделей в бэггинге',
    'checkBox_voting_hard': 'Жёсткое голосование',
    'checkBox_calibr': 'Калибровка вероятностей', 'comboBox_calibr_method': 'Метод калибровки',
    'spinBox_n_cross_val': 'Число фолдов для калибровки',
}

MODEL_LABELS = {
    'checkBox_e_stop_mlp': 'MLP · Ранняя остановка', 'checkBox_estop_torch': 'PyTorch · Ранняя остановка',
    'checkBox_fit_intercept': 'Свободный член', 'checkBox_knn_weights': 'Взвешивание соседей по расстоянию',
    'checkBox_splitter_rnd': 'Случайный выбор разбиения',
    'comboBox_activation_mlp': 'MLP · Функция активации', 'comboBox_activation_torch': 'PyTorch · Функция активации',
    'comboBox_gpc_multi': 'Гауссовский процесс · Стратегия для нескольких классов',
    'comboBox_loss_torch': 'PyTorch · Функция потерь', 'comboBox_optimizer_torch': 'PyTorch · Оптимизатор',
    'comboBox_max_features_rfr': 'Доля признаков для разбиения в случайном лесе',
    'comboBox_solvar_mlp': 'MLP · Оптимизатор', 'comboBox_svr_kernel': 'Опорные векторы · Ядро',
    'doubleSpinBox_alpha': 'Регуляризация α', 'doubleSpinBox_alpha_mlp': 'MLP · Регуляризация α',
    'doubleSpinBox_alpha_xgb': 'XGBoost · Регуляризация α', 'doubleSpinBox_decay_torch': 'PyTorch · Weight decay',
    'doubleSpinBox_dropout_torch': 'PyTorch · Dropout', 'doubleSpinBox_epsilon_svr': 'Опорные векторы · ε',
    'doubleSpinBox_gpc_scale': 'Гауссовский процесс · Масштаб ядра',
    'doubleSpinBox_gpc_wigth': 'Гауссовский процесс · Ширина ядра',
    'doubleSpinBox_gpr_alpha': 'Гауссовский процесс · α', 'doubleSpinBox_gpr_const': 'Гауссовский процесс · Константа ядра',
    'doubleSpinBox_gpr_scale': 'Гауссовский процесс · Масштаб ядра',
    'doubleSpinBox_l1_lgbm': 'LightGBM · Регуляризация L1', 'doubleSpinBox_l1_ratio': 'Elastic Net · Доля L1',
    'doubleSpinBox_l2_lgbm': 'LightGBM · Регуляризация L2',
    'doubleSpinBox_learning_rate': 'Градиентный бустинг · Скорость обучения',
    'doubleSpinBox_learning_rate_gbr': 'Градиентный бустинг · Скорость обучения',
    'doubleSpinBox_learning_rate_xgb': 'XGBoost · Скорость обучения',
    'doubleSpinBox_lgbm_feature': 'LightGBM · Доля признаков на дерево',
    'doubleSpinBox_lgbm_spatial_loss': 'LightGBM · Вес пространственного штрафа',
    'doubleSpinBox_lgbm_spatial_radius': 'LightGBM · Радиус пространственного штрафа (м)',
    'doubleSpinBox_lgbm_subsample': 'LightGBM · Доля строк на дерево',
    'doubleSpinBox_lr_lgbm': 'LightGBM · Скорость обучения', 'doubleSpinBox_lr_mlp': 'MLP · Скорость обучения',
    'doubleSpinBox_lr_torch': 'PyTorch · Скорость обучения', 'doubleSpinBox_qda_reg_param': 'QDA · Регуляризация',
    'doubleSpinBox_subsample_gbr': 'Градиентный бустинг · Доля обучающих строк',
    'doubleSpinBox_svr_c': 'Опорные векторы · Параметр C', 'doubleSpinBox_valid_mlp': 'MLP · Доля валидационной выборки',
    'lineEdit_layer_mlp': 'MLP · Размеры скрытых слоёв', 'lineEdit_layers_torch': 'PyTorch · Размеры скрытых слоёв',
    'spinBox_depth_gbr': 'Градиентный бустинг · Максимальная глубина',
    'spinBox_depth_rfr': 'Случайный лес · Максимальная глубина', 'spinBox_depth_xgb': 'XGBoost · Максимальная глубина',
    'spinBox_epochs_torch': 'PyTorch · Число эпох', 'spinBox_estim_lgbm': 'LightGBM · Число деревьев',
    'spinBox_gnb_var_smooth': 'Наивный Байес · Показатель сглаживания (10⁻ⁿ)',
    'spinBox_gpc_n_restart': 'Гауссовский процесс · Перезапуски оптимизации',
    'spinBox_gpr_n_restart': 'Гауссовский процесс · Перезапуски оптимизации',
    'spinBox_lgbm_child': 'LightGBM · Минимум строк в листе', 'spinBox_lgbm_num_leaves': 'LightGBM · Число листьев',
    'spinBox_lgbm_sub_freq': 'LightGBM · Частота отбора строк', 'spinBox_max_iter': 'MLP · Максимум итераций',
    'spinBox_min_sample_leaf': 'Случайный лес · Минимум строк в листе',
    'spinBox_min_sample_leaf_gbr': 'Градиентный бустинг · Минимум строк в листе',
    'spinBox_min_sample_split': 'Случайный лес · Минимум строк для разбиения',
    'spinBox_min_sample_split_gbr': 'Градиентный бустинг · Минимум строк для разбиения',
    'spinBox_n_estimators': 'Градиентный бустинг · Число деревьев',
    'spinBox_n_estimators_gbr': 'Градиентный бустинг · Число деревьев',
    'spinBox_n_estimators_xgb': 'XGBoost · Число деревьев', 'spinBox_xgb_estim': 'XGBoost · Число деревьев',
    'spinBox_neighbors': 'Число ближайших соседей', 'spinBox_rfc_n': 'Число деревьев в ансамбле',
    'spinBox_rfr_n': 'Число деревьев в ансамбле', 'spinBox_stop_patience': 'PyTorch · Эпохи без улучшения до остановки',
}


def _model_title(model):
    name = MODEL_NAMES.get(model)
    return f'{name} ({model})' if name else model


class CovReportSettings(QtWidgets.QWidget):
    def __init__(self, settings):
        super().__init__()
        layout = QtWidgets.QVBoxLayout(self)
        overview = QtWidgets.QFormLayout()
        layout.addLayout(overview)
        mask_id = settings.get('mask_id')
        if 'mask_id' not in settings:
            mask = 'Сведения о маске не сохранены'
        else:
            mask = 'Не использовалась' if mask_id is None else f'Использовалась · ID {mask_id}'
        features = settings['features']
        for label, value in (
            ('Анализ', f'{settings["title"]} · ID {settings["analysis"]}'),
            ('Задача', 'Классификация' if settings['classification'] else 'Регрессия'),
            ('Модель', _model_title(settings['model'])),
            ('Маска признаков', mask),
        ):
            text = QtWidgets.QLabel(value)
            text.setTextFormat(QtCore.Qt.PlainText)
            text.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
            text.setWordWrap(True)
            overview.addRow(label, text)

        tabs = QtWidgets.QTabWidget()
        layout.addWidget(tabs, stretch=1)
        tabs.addTab(self._parameters(settings), 'Параметры расчёта')
        feature_list = QtWidgets.QPlainTextEdit('\n'.join(features))
        feature_list.setObjectName('covReportFeatures')
        feature_list.setReadOnly(True)
        feature_list.setLineWrapMode(QtWidgets.QPlainTextEdit.NoWrap)
        tabs.addTab(feature_list, f'Признаки ({len(features)})')

    @staticmethod
    def _parameters(settings):
        tree = QtWidgets.QTreeWidget()
        tree.setObjectName('covReportParameters')
        tree.setColumnCount(2)
        tree.setHeaderLabels(['Параметр', 'Значение'])
        tree.header().setSectionResizeMode(0, QtWidgets.QHeaderView.ResizeToContents)
        tree.setAlternatingRowColors(True)

        minimum = settings['minimum_well_share']
        validation = [
            ('Минимальная доля скважин на объекте', f'{minimum:.2%}' if minimum else 'Без ограничения'),
            ('Начальное значение генератора (seed)', settings['seed']),
        ]
        if 'row_count' in settings:
            validation.append(('Строк в исходной выборке', settings['row_count']))
        if settings['classification']:
            validation.append(('Классы', ', '.join(map(str, settings['labels']))))

        model, ensemble, preprocessing = [], [], []
        for key, value in settings['controls'].items():
            if key == 'buttonGroup':
                if settings['model'] != value:
                    label = 'Финальная модель' if settings['model'] == 'STACK' else 'Модель, выбранная в форме'
                    model.append((label, _model_title(value)))
            elif key in PREPROCESSING_LABELS:
                preprocessing.append((PREPROCESSING_LABELS[key], value))
            elif key.startswith('checkBox_stv_'):
                code = key.removeprefix('checkBox_stv_').upper()
                ensemble.append((_model_title(code), value))
            elif key in ENSEMBLE_LABELS:
                ensemble.append((ENSEMBLE_LABELS[key], value))
            else:
                model.append((MODEL_LABELS.get(key, key.partition('_')[2].replace('_', ' ') or key), value))

        for title, rows in (('Модель', model), ('Ансамбль и калибровка', ensemble),
                            ('Подготовка данных', preprocessing), ('Условия проверки', validation)):
            if rows:
                group = QtWidgets.QTreeWidgetItem(tree, [title])
                for label, value in rows:
                    if isinstance(value, bool):
                        value = 'Да' if value else 'Нет'
                    item = QtWidgets.QTreeWidgetItem(group, [label, str(value)])
                    item.setToolTip(1, str(value))
                group.setExpanded(True)
        return tree
