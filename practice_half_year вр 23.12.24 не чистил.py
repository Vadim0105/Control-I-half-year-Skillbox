import logging
import os
from datetime import datetime
import dill
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.compose import make_column_selector  # Не понятно
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.datasets import make_classification
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import roc_curve, auc
from sklearn.metrics import roc_auc_score

# Путь до рабочей папки. Внешний.
os.environ['PROJECT_PATH'] = os.path.expanduser('~/SberAutoSubscription')
path = os.environ.get('PROJECT_PATH', '.')
def visit_data_time(df_result):
    # Столбец visit_date содержит даты а столбец visit_time время. Меняем тип данных.
#    df_result['visit_date'] = pd.to_datetime(df_result['visit_date'], infer_datetime_format=True)
    df_result['visit_date'] = pd.to_datetime(df_result['visit_date'], format='%Y-%m-%d')
    df_result['visit_time'] = pd.to_datetime(df_result['visit_time'], format='%H:%M:%S')
    # Из visit_date возьму месяц.
    df_result['month'] = pd.DatetimeIndex(df_result['visit_date']).month
    # Из visit_time возьму час.
    df_result['hour'] = pd.DatetimeIndex(df_result['visit_time']).hour
    df_result = df_result.drop(columns=['visit_date', 'visit_time'])
    df_result['month'] = df_result[('month')].values.astype("int16")
    df_result['hour'] = df_result[('hour')].values.astype("int16")
    std_scaler1 = StandardScaler()
    std_scaler1.fit(df_result[['month']])
    print('Среднее:', std_scaler1.mean_)
    print('Дисперсия', std_scaler1.var_)
    df_result[['month']] = std_scaler1.transform(df_result[['month']])
    std_scaler2 = StandardScaler()
    std_scaler2.fit(df_result[['hour']])
    print('Среднее:', std_scaler2.mean_)
    print('Дисперсия', std_scaler2.var_)
    df_result[['hour']] = std_scaler2.transform(df_result[['hour']])
    return df_result

def none_not_set(df_result):
    list_columns = df_result.select_dtypes(['object']).columns
    for column in (list_columns):
        df_result[column] = df_result[column].replace('(none)', np.nan)
        df_result[column] = df_result[column].replace('(not set)', np.nan)
    return df_result

# Отберу позиции по столбцам. Оставлю те которые больше 1732. Остальные переведу под общее название other
def df_other(df_result):
    list_columns = df_result.select_dtypes(['object']).columns
    for column in (list_columns):
        ser = df_result[column].value_counts(dropna=False)

        ser_min = ser.gt(27959)
        boolean_series = ser_min == True
        filtered_indexes = ser_min[boolean_series].index.tolist()

        df_result["col"] = (df_result[column].isin(filtered_indexes)).astype(int)
        df_result.loc[df_result['col'] == 0, column] = 'other'
        df_result[column].value_counts(dropna=False)
        df_result = df_result.drop(columns='col')
    return df_result

def main(dill=None):
    # Загружаем файлы и формируем дата фреймы
    df_sessions = pd.read_csv(f'{path}/date/ga_sessions.csv', usecols=['session_id',
                                                                                      'utm_source',
                                                                                      'utm_medium',
                                                                                      'utm_campaign',
                                                                                      'utm_adcontent',
                                                                                      'utm_keyword',
                                                                                      'device_category',
                                                                                      'device_os',
                                                                                      'device_brand',
                                                                                      'device_model',
                                                                                      'device_screen_resolution',
                                                                                      'device_browser',
                                                                                      'geo_country',
                                                                                      'geo_city',
                                                                                      'visit_date',
                                                                                      'visit_time'
                                                                                     ] , low_memory=False)
    print(df_sessions)
    df_hits = pd.read_csv(f'{path}/date/ga_hits.csv', usecols=['session_id',
                                                                             'event_action'], low_memory=False)
    print(df_hits)
    # Исходя из логики что session_id свподает в обеих таблицах объеденим дата фреймы.
    df_result = df_sessions.merge(df_hits[["session_id", "event_action"]], how="inner", on="session_id")

    # Удалим дубликаты в колонке "session_id"
    df_result = df_result.drop_duplicates(subset=["session_id"], keep="first")
    # Определим значения признака event_action
    # Из колонки на event_action создадим колонку target с целевой метки 1 или 0.
    # Целевые признаки sub_car_clim_claim, sub_car_claim_submit_click, sub_open_dialog_click,
    # sub_custom_question_submit_click, sub_call_number_click, sub_callback_click, sub_submit_success,
    # sub_car_request_submit_click возьмём за положительную с метку = 1
    df_result["target"] = (
        df_result["event_action"]
        .isin(
            [
                "sub_car_claim_click",
                "sub_car_claim_submit_click",
                "sub_open_dialog_click",
                "sub_custom_question_submit_click",
                "sub_call_number_click",
                "sub_callback_submit_click",
                "sub_submit_success",
                "sub_car_request_submit_click",
            ]
        )
        .astype(int)
    )

    # Поменияем int64 на int8 в target
    df_result['target'] = df_result[('target')].values.astype("int8")

    # Удалим event_action session_id за ненадобностью
    df_result = df_result.drop(columns=['event_action', 'session_id'])

    # Удалим не информативные
#    df_result = df_result.drop(columns=['device_model', 'utm_keyword', 'device_os', 'visit_number', 'client_id'])

    # Целевая переменная отделяется от предикторов и приводится к числовому виду
    X = df_result.drop('target', axis=1)
    y = df_result.target
#    y = df_result['target'] = pd.factorize(df_result['target'])[0] # Для котегориальных переменных
    # Сохраним в переменную numerical имена всех числовых признаков нашего датасета
#    numerical_features = make_column_selector(dtype_include=['int64', 'float64'])
#    numerical_features = X.select_dtypes(include=['int64', 'float16']).columns # Взято 31.2 pipeline. Скилбокс2.
    numerical_features = make_column_selector(dtype_include=['int16'])
    # Сохраним в переменную categorical имена всех категориальных признаков нашего датасета
#    categorical_features = X.select_dtypes(include=['object']).columns # Взято 31.2 pipeline. Скилбокс2.
    categorical_features = make_column_selector(dtype_include=object)

    # Стратегия ‘median’ заполняет пропуски средним значением
    numerical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    # Стратегия ‘most_frequent’ заполняет пропуски самыми часто встречающимися значениями
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(handle_unknown='ignore'))
    ])

# Объеденяем преобразованные числовые данные
    column_transformer = ColumnTransformer(transformers=[
        ('numerical', numerical_transformer, numerical_features),
        ('categorical', categorical_transformer, categorical_features)
    ])

    preprocessor = Pipeline(steps=[
        ('visit_month_haur', FunctionTransformer(visit_data_time)), # Формируется модель. Обрабатывается дата и время
        ('df_s_NaN', FunctionTransformer(none_not_set)), # Форм. модель. Заменяются (none, not_set на NaN)
        ('dfother', FunctionTransformer(df_other)), # Форм. модель. Часть строковых данных заменяется на other.
        ('column_transformer', column_transformer) # Ф. модель. Применяются mode, median.
    ])

#    piperocauc = Pipeline (steps=[
#        ('rocauc', FunctionTransformer(roc_auc))
#    ])
#    print(piperocauc)

# Попытка с ROC_AUC
    best_score = .0
    best_pipe = None
#    for model in models:
#        pipe = Pipeline(steps=[
#            ('preprocessor', preprocessor),
#            ('classifier', model)
#        ])
    X, y = make_classification(n_samples=1000, n_classes=2, n_features=20, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    for model in (LogisticRegression, KNeighborsClassifier, DecisionTreeClassifier, MLPClassifier):
        auc_score = roc_auc_score(y_test, (model.fit(X_train, y_train).predict_proba(X_test))[:, 1])
        print(f'Показатели ROK-AUC {model}: {auc_score}')

#        score = cross_val_score(pipe, X, y, cv=4, scoring='accuracy')
#        print(f'model: {type(model).__name__}, acc_mean: {score.mean():.4f}, acc_std: {score.std():.4f}')

        pipe = Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('classifier', model)
        ])

        if auc_score > best_score:
            best_score = auc_score
            best_pipe = pipe


    best_pipe.fit(X, y)
    print(f'best model: {type(best_pipe.named_steps["classifier"]).__name__}, accuracy: {best_score:.4f}')
    joblib.dump({
        'model':best_pipe,
        'metadate':{
            'name':'loanprediction papelane',
            'avthor':'Mystor X',
            'version': 1,
            'date': datetime.datetime.now(),
            'type': type(best_pipe.named_steps["classifier"]).__name__,
            'accuracy': best_score
        }
    }, 'loan_pipe.pkl')





if __name__ == '__main__':
    main()


    X, y = make_classification(n_samples=1000, n_classes=2, n_features=20, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
#    model1 = LogisticRegression()
#    model1.fit(X_train, y_train)
#    pred_prob1 = model1.predict_proba(X_test)
#    auc_score1 = roc_auc_score(y_test, pred_prob1[:, 1])

    for model in (LogisticRegression, KNeighborsClassifier, DecisionTreeClassifier, MLPClassifier):
        auc_score = roc_auc_score(y_test, (model.fit(X_train, y_train).predict_proba(X_test))[:, 1])
        print(f'Показатели ROK-AUC {model}: {auc_score}')
    #    prn = (auc_score1, auc_score2, auc_score3, auc_score4)
#    prn = (
#        f'Показатели ROK-AUC LogisticRegression {auc_score1} KNeighborsClassifier {auc_score2}'
#        f' DecisionTreeClassifier {auc_score3} MLPClassifier {auc_score4}')
#    return prn

# Надо подумать
    pipelogreg.fit(X, y)
#    model_filename = f'{path}/models/practice_half_year_{datetime.now().strftime("%Y%m%d%H%M")}.pkl'
    with open(f'{path}/models/practice_half_year_{datetime.now().strftime("%Y%m%d%H%M")}.pkl', 'wb') as file:
        dill.dump(pipelogreg, file)

#        dill.dump({
#            'model': pipelogreg,
#            'metadata': {
#                'name': '«СберАвтоподписка»',
#                'author': 'В.Г. Прокопец',
#                'version': 1,
#                'date': datetime.now(),
#                'model': 'LogisticRegression'
#            }
#        }, file, recurse=True)
#    logging.info(f'Model is saved as {model_filename}')

    models = (
        LogisticRegression(solver='liblinear'),
        RandomForestClassifier(),
        MLPClassifier(activation='logistic', hidden_layer_sizes=(256, 128, 64))
    )