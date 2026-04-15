from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd
import numpy as np
import json
import os
import hashlib
import uuid
import base64
import io
import traceback
import time
import requests
import psutil
import warnings as pywarnings

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestClassifier, RandomForestRegressor, 
    GradientBoostingClassifier, GradientBoostingRegressor
)
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.metrics import accuracy_score, r2_score

from dotenv import load_dotenv

# Load .env file
load_dotenv()

# Initialize FastAPI app
app = FastAPI()

# Add CORS middleware allowing all origins
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)

# PART 1 - Redis cache functions
def get_cache(cache_key):
    try:
        url = f"{os.getenv('UPSTASH_REDIS_REST_URL')}/get/{cache_key}"
        headers = {"Authorization": f"Bearer {os.getenv('UPSTASH_REDIS_REST_TOKEN')}"}
        response = requests.get(url, headers=headers)
        if response.status_code == 200:
            result = response.json().get("result")
            if result is not None:
                return json.loads(result)
        return None
    except Exception as e:
        return None

def set_cache(cache_key, data):
    try:
        url = f"{os.getenv('UPSTASH_REDIS_REST_URL')}/set/{cache_key}"
        headers = {"Authorization": f"Bearer {os.getenv('UPSTASH_REDIS_REST_TOKEN')}"}
        body = {"value": json.dumps(data), "ex": 86400}
        requests.post(url, headers=headers, json=body)
    except Exception as e:
        pass

# PART 2 - Supabase save function
def save_to_supabase(session_id, file_name, target_column, task_type, results, best_model, ai_report):
    try:
        url = f"{os.getenv('SUPABASE_URL')}/rest/v1/benchmark_sessions"
        headers = {
            "apikey": os.getenv("SUPABASE_KEY", ""),
            "Authorization": f"Bearer {os.getenv('SUPABASE_KEY', '')}",
            "Content-Type": "application/json",
            "Prefer": "return=minimal"
        }
        body = {
            "session_id": session_id,
            "file_name": file_name,
            "target_column": target_column,
            "task_type": task_type,
            "results": json.dumps(results),
            "best_model": best_model,
            "ai_report": ai_report
        }
        response = requests.post(url, headers=headers, json=body)
        print(f"Status code: {response.status_code}")
        if response.status_code != 201:
            print(response.text)
    except Exception as e:
        print(f"Error saving to supabase: {e}")

# PART 3 - History endpoint
@app.get("/history")
def get_history():
    try:
        url = f"{os.getenv('SUPABASE_URL')}/rest/v1/benchmark_sessions?select=*&order=created_at.desc&limit=10"
        headers = {
            "apikey": os.getenv("SUPABASE_KEY", ""),
            "Authorization": f"Bearer {os.getenv('SUPABASE_KEY', '')}"
        }
        response = requests.get(url, headers=headers)
        if response.status_code == 200:
            return response.json()
        return []
    except Exception as e:
        return []

# PART 4 - preprocessing and validation guardrails
class AutoMLPipelineError(ValueError):
    def __init__(self, message, code="invalid_dataset", details=None):
        super().__init__(message)
        self.message = message
        self.code = code
        self.details = details or {}


def _seconds_since_midnight(dt_series):
    return (
        dt_series.dt.hour * 3600
        + dt_series.dt.minute * 60
        + dt_series.dt.second
        + dt_series.dt.microsecond / 1_000_000
    ).astype("float64")


def _clean_series(series):
    cleaned = pd.Series(series).copy()
    if cleaned.dtype == object or pd.api.types.is_string_dtype(cleaned):
        cleaned = cleaned.replace(r"^\s*$", np.nan, regex=True)
    return cleaned


def _safe_to_datetime(series):
    with pywarnings.catch_warnings():
        pywarnings.simplefilter("ignore", UserWarning)
        return pd.to_datetime(series, errors="coerce")


def _infer_target_kind(y_series):
    non_null = y_series.dropna()
    if non_null.empty:
        raise AutoMLPipelineError(
            "Selected target column is not suitable for ML",
            code="empty_target",
            details={"reason": "Target column has no non-null values."},
        )

    numeric_values = pd.to_numeric(non_null, errors="coerce")
    if numeric_values.notna().all():
        return "numeric"

    parsed_dt = _safe_to_datetime(non_null)
    parse_rate = parsed_dt.notna().mean()
    if parse_rate >= 0.8:
        return "time"

    unique_count = non_null.astype(str).nunique(dropna=True)
    if unique_count < 20:
        return "categorical"

    raise AutoMLPipelineError(
        "High-cardinality text column cannot be target",
        code="high_cardinality_target",
        details={"unique_values": int(unique_count)},
    )


def preprocess_target(y, requested_task_type=None):
    y_series = _clean_series(pd.Series(y))
    total_rows = len(y_series)
    valid_mask = y_series.notna()
    target_kind = _infer_target_kind(y_series)
    warnings = []

    if target_kind == "numeric":
        numeric_y = pd.to_numeric(y_series, errors="coerce")
        valid_mask = numeric_y.notna()
        y_clean = numeric_y.astype("float64")
        inferred_task_type = "regression"
    elif target_kind == "time":
        dt_values = _safe_to_datetime(y_series)
        valid_mask = dt_values.notna()
        if valid_mask.sum() == 0:
            raise AutoMLPipelineError(
                "Selected target column is not suitable for ML",
                code="invalid_time_target",
                details={"reason": "No parseable time or datetime values were found."},
            )
        y_clean = _seconds_since_midnight(dt_values)
        inferred_task_type = "regression"
        warnings.append("Time column detected. Switching to regression.")
    else:
        categorical_values = y_series[valid_mask].astype(str)
        if categorical_values.nunique(dropna=True) < 2:
            raise AutoMLPipelineError(
                "Selected target column is not suitable for ML",
                code="single_class_target",
                details={"reason": "Target has fewer than 2 distinct values."},
            )

        encoder = LabelEncoder()
        try:
            encoded = encoder.fit_transform(categorical_values)
        except Exception as exc:
            raise AutoMLPipelineError(
                "Target column is non-numeric and could not be encoded",
                code="unencodable_target",
                details={"reason": "Label encoding failed."},
            ) from exc

        y_clean = pd.Series(np.nan, index=y_series.index, dtype="float64")
        y_clean.loc[valid_mask] = encoded.astype("float64")
        inferred_task_type = "classification"

    if requested_task_type in {"classification", "regression"} and requested_task_type != inferred_task_type:
        warnings.append("Task type auto-corrected based on target column")
    elif requested_task_type not in {None, "classification", "regression"}:
        warnings.append("Invalid user task type ignored; task type auto-corrected based on target column")

    print(f"Detected target type: {target_kind}")
    print(f"Final task type: {inferred_task_type}")
    print(f"Rows before target cleaning: {total_rows}")
    print(f"Rows after target cleaning: {int(valid_mask.sum())}")
    if total_rows > 0:
        print(f"Percent retained after target cleaning: {round((int(valid_mask.sum()) / total_rows) * 100, 2)}%")

    return y_clean.astype("float64"), valid_mask, inferred_task_type, warnings, target_kind


def preprocess_features(X):
    X = pd.DataFrame(X).copy()
    warnings = []

    X = X.dropna(axis=1, how="all")
    constant_cols = [col for col in X.columns if X[col].nunique(dropna=False) <= 1]
    if constant_cols:
        X = X.drop(columns=constant_cols)

    datetime_cols = []
    for col in list(X.columns):
        series = X[col]
        if pd.api.types.is_datetime64_any_dtype(series):
            datetime_cols.append(col)
            continue
        if pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series):
            parsed = _safe_to_datetime(series)
            parse_rate = parsed.notna().mean() if len(parsed) else 0
            if parse_rate >= 0.8:
                X[col] = parsed
                datetime_cols.append(col)

    if datetime_cols:
        expanded = pd.DataFrame(index=X.index)
        for col in datetime_cols:
            parsed = _safe_to_datetime(X[col])
            expanded[f"{col}_hour"] = parsed.dt.hour
            expanded[f"{col}_day"] = parsed.dt.day
            expanded[f"{col}_month"] = parsed.dt.month
        X = X.drop(columns=datetime_cols)
        X = pd.concat([X, expanded], axis=1)
        warnings.append("Datetime feature columns expanded into hour/day/month components")

    categorical_cols = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    if categorical_cols:
        for col in categorical_cols:
            X[col] = X[col].fillna("Unknown").astype(str)
        X = pd.get_dummies(X, columns=categorical_cols, drop_first=False)
        warnings.append("Categorical feature columns one-hot encoded")

    for col in X.columns:
        if not pd.api.types.is_numeric_dtype(X[col]):
            X[col] = pd.to_numeric(X[col], errors="coerce")

    X = X.replace([np.inf, -np.inf], np.nan)
    for col in X.columns:
        if X[col].isna().any():
            fill_value = X[col].median()
            if pd.isna(fill_value):
                fill_value = 0.0
            X[col] = X[col].fillna(fill_value)

    constant_cols = [col for col in X.columns if X[col].nunique(dropna=False) <= 1]
    if constant_cols:
        X = X.drop(columns=constant_cols)

    if X.shape[1] == 0:
        raise AutoMLPipelineError(
            "Selected target column is not suitable for ML",
            code="no_features",
            details={"reason": "No usable feature columns remained after preprocessing."},
        )

    X = X.astype("float64")
    feature_names = X.columns.tolist()
    return X, feature_names, warnings


def validate_target_health(total_rows, valid_rows):
    if total_rows <= 0:
        raise AutoMLPipelineError(
            "Invalid dataset: too many corrupted or missing target values",
            code="empty_dataset",
            details={"reason": "Dataset contains no rows."},
        )

    percent_valid = valid_rows / total_rows
    print(f"Valid rows after target cleaning: {valid_rows}")
    print(f"Percent valid after target cleaning: {round(percent_valid * 100, 2)}%")

    if valid_rows < 10 or percent_valid < 0.5:
        raise AutoMLPipelineError(
            "Invalid dataset: too many corrupted or missing target values",
            code="low_target_quality",
            details={
                "total_rows": int(total_rows),
                "valid_rows": int(valid_rows),
                "percent_valid": round(percent_valid, 4),
            },
        )


def validate_dataset(X, y, total_rows=None, valid_rows=None, minimum_rows=10):
    X_df = pd.DataFrame(X).copy()
    y_series = pd.Series(y).copy()

    if len(X_df) != len(y_series):
        raise AutoMLPipelineError(
            "Dataset shape mismatch",
            code="shape_mismatch",
            details={"features_rows": int(len(X_df)), "target_rows": int(len(y_series))},
        )

    if total_rows is not None and valid_rows is not None:
        validate_target_health(total_rows, valid_rows)

    if len(X_df) < minimum_rows:
        raise AutoMLPipelineError(
            "Dataset too small after cleaning",
            code="dataset_too_small",
            details={"rows": int(len(X_df)), "minimum_rows": int(minimum_rows)},
        )

    X_numeric = X_df.apply(pd.to_numeric, errors="coerce")
    y_numeric = pd.to_numeric(y_series, errors="coerce")

    if X_numeric.isna().any().any() or y_numeric.isna().any():
        raise AutoMLPipelineError(
            "Final validation failed: X or y still contains NaN values",
            code="nan_after_cleaning",
            details={
                "x_nan": bool(X_numeric.isna().any().any()),
                "y_nan": bool(y_numeric.isna().any()),
            },
        )

    if not np.isfinite(X_numeric.to_numpy()).all() or not np.isfinite(y_numeric.to_numpy()).all():
        raise AutoMLPipelineError(
            "Final validation failed: X or y contains non-finite values",
            code="non_finite_values",
        )

    return X_numeric.to_numpy(dtype="float64"), y_numeric.to_numpy(dtype="float64")


def preprocess_data(df, target_column, requested_task_type=None):
    total_rows = len(df)
    if target_column not in df.columns:
        raise AutoMLPipelineError(
            f"Target column '{target_column}' not found",
            code="missing_target",
        )

    y_clean, valid_mask, task_type, warnings, target_kind = preprocess_target(
        df[target_column],
        requested_task_type=requested_task_type,
    )

    df = df.loc[valid_mask].copy()
    y_clean = y_clean.loc[valid_mask].astype("float64")
    valid_rows = len(df)

    validate_target_health(total_rows, valid_rows)

    X = df.drop(columns=[target_column])
    X, feature_names, feature_warnings = preprocess_features(X)
    warnings.extend(feature_warnings)

    X, y_clean = validate_dataset(
        X,
        y_clean,
        total_rows=total_rows,
        valid_rows=valid_rows,
        minimum_rows=10,
    )

    print(f"Rows before cleaning: {total_rows}")
    print(f"Rows after cleaning: {len(y_clean)}")
    if total_rows > 0:
        print(f"Percent data retained: {round((len(y_clean) / total_rows) * 100, 2)}%")

    return X, y_clean, feature_names, task_type, warnings, target_kind


# PART 5 - run_benchmark function
def run_benchmark(X, y, task_type):
    X, y = validate_dataset(X, y, minimum_rows=10)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    X_train, y_train = validate_dataset(X_train, y_train, minimum_rows=10)
    
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    
    if task_type == 'classification':
        models = {
            "Logistic Regression": LogisticRegression(max_iter=1000),
            "Decision Tree": DecisionTreeClassifier(random_state=42),
            "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
            "Gradient Boosting": GradientBoostingClassifier(random_state=42),
            "KNN": KNeighborsClassifier()
        }
    else:
        models = {
            "Linear Regression": LinearRegression(),
            "Decision Tree": DecisionTreeRegressor(random_state=42),
            "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42),
            "Gradient Boosting": GradientBoostingRegressor(random_state=42),
            "KNN": KNeighborsRegressor()
        }
        
    results = {}
    trained_models = {}
    
    for model_name, model in models.items():
        process = psutil.Process()
        memory_before = process.memory_info().rss / 1024 / 1024

        start_time = time.time()
        model.fit(X_train, y_train)
        training_time = round((time.time() - start_time) * 1000, 2)
        
        memory_after = process.memory_info().rss / 1024 / 1024
        memory_used = round(memory_after - memory_before, 2)
        
        y_pred = model.predict(X_test)
        
        if task_type == 'classification':
            score = round(accuracy_score(y_test, y_pred) * 100, 2)
        else:
            score = round(r2_score(y_test, y_pred), 4)
            
        results[model_name] = {
            "score": score,
            "training_time": training_time,
            "memory_used": memory_used
        }
        trained_models[model_name] = model
        
    return results, trained_models

# PART 6 - get_feature_importance function
def get_feature_importance(models_dict, feature_names, task_type):
    model = None
    if "Random Forest" in models_dict:
        model = models_dict["Random Forest"]
    elif "Gradient Boosting" in models_dict:
        model = models_dict["Gradient Boosting"]
    elif "Decision Tree" in models_dict:
        model = models_dict["Decision Tree"]
        
    if model is not None and hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
        feature_importance_list = [
            {"feature": feature_names[i], "importance": float(importances[i])} 
            for i in range(len(feature_names))
        ]
        feature_importance_list.sort(key=lambda x: x["importance"], reverse=True)
        return feature_importance_list[:10]
        
    return []

# PART 7 - generate_report function
def generate_report(results, best_model, task_type, file_name):
    try:
        url = "https://api.groq.com/openai/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {os.getenv('GROQ_API_KEY')}",
            "Content-Type": "application/json"
        }
        payload = {
            "model": "llama-3.1-8b-instant",
            "messages": [
                {
                    "role": "system",
                    "content": "You are an ML expert. Given benchmark results recommend which model to use and why. Be specific and under 100 words."
                },
                {
                    "role": "user",
                    "content": f"File: {file_name} Task: {task_type} Best model: {best_model} Results: {json.dumps(results)}"
                }
            ]
        }
        response = requests.post(url, headers=headers, json=payload)
        if response.status_code == 200:
            data = response.json()
            return data.get("choices", [{}])[0].get("message", {}).get("content", "Report unavailable")
        return "Report unavailable"
    except Exception as e:
        return "Report unavailable"

def _error_payload(exc):
    if isinstance(exc, AutoMLPipelineError):
        return {
            "error": exc.message,
            "code": exc.code,
            "details": exc.details,
        }
    return {
        "error": "Unexpected pipeline failure",
        "code": "unexpected_error",
        "details": {"message": str(exc)},
    }


# PART 8 - WebSocket endpoint
@app.websocket("/ws/benchmark")
async def websocket_benchmark(websocket: WebSocket):
    await websocket.accept()
    print("WebSocket connected")
    
    try:
        raw_data = await websocket.receive_text()
        data = json.loads(raw_data)
        
        filename = data.get("filename")
        base64_data = data.get("data")
        target_column = data.get("target_column")
        task_type = data.get("task_type")
        
        print("Data received")
        
        decoded_bytes = base64.b64decode(base64_data)
        hash_input = decoded_bytes + target_column.encode('utf-8') + task_type.encode('utf-8')
        cache_key = hashlib.md5(hash_input).hexdigest()
        
        await websocket.send_json({"step": "Checking cache...", "progress": 5})
        
        cached_result = get_cache(cache_key)
        if cached_result:
            await websocket.send_json({"step": "Checking cache...", "progress": 95})
            cached_result["progress"] = 100
            await websocket.send_json(cached_result)
            return
            
        await websocket.send_json({"step": "Parsing CSV...", "progress": 15})
        df = pd.read_csv(io.BytesIO(decoded_bytes))
        
        if target_column not in df.columns:
            await websocket.send_json(
                {
                    "error": f"Target column '{target_column}' not found",
                    "code": "missing_target",
                }
            )
            await websocket.close()
            return
            
        await websocket.send_json({"step": "Preprocessing data...", "progress": 25})
        X, y, feature_names, detected_task_type, warnings, target_kind = preprocess_data(
            df,
            target_column,
            requested_task_type=task_type,
        )

        if warnings:
            await websocket.send_json({"warning": warnings[0], "warnings": warnings, "progress": 28})

        task_type = detected_task_type
        
        await websocket.send_json({"step": "Training Logistic Regression...", "progress": 35})
        await websocket.send_json({"step": "Training Decision Tree...", "progress": 45})
        await websocket.send_json({"step": "Training Random Forest...", "progress": 55})
        await websocket.send_json({"step": "Training Gradient Boosting...", "progress": 65})
        await websocket.send_json({"step": "Training KNN...", "progress": 75})
        
        results_dict, models_dict = run_benchmark(X, y, task_type)
        best_model = max(results_dict, key=lambda k: results_dict[k]["score"])
        importance_list = get_feature_importance(models_dict, feature_names, task_type)
        
        await websocket.send_json({"step": "Generating AI report...", "progress": 85})
        ai_report = generate_report(results_dict, best_model, task_type, filename)
        
        await websocket.send_json({"step": "Saving to history...", "progress": 92})
        
        session_id = str(uuid.uuid4())
        
        final_result = {
            "step": "Complete",
            "progress": 100,
            "results": results_dict,
            "best_model": best_model,
            "feature_importance": importance_list,
            "ai_report": ai_report,
            "session_id": session_id,
            "detected_task_type": task_type,
            "warning": warnings[0] if warnings else None,
            "warnings": warnings,
            "target_kind": target_kind
        }
        
        set_cache(cache_key, final_result)
        save_to_supabase(session_id, filename, target_column, task_type, results_dict, best_model, ai_report)
        
        await websocket.send_json(final_result)
        
    except WebSocketDisconnect:
        pass
    except Exception as e:
        traceback.print_exc()
        try:
            await websocket.send_json(_error_payload(e))
        except:
            pass

# PART 9 - Health check
@app.get("/health")
def health_check():
    return {"status": "ok"}
