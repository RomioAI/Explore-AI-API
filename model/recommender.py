"""
Recommender module: load/save artifacts, recommend, retrain.
"""
import os
import json
import joblib
from typing import List, Dict, Any, Tuple, Optional
import numpy as np
import pandas as pd
from scipy import sparse
from implicit.als import AlternatingLeastSquares
from utils.supabase_client import get_supabase_client

ARTIFACT_DIR = os.path.join(os.path.dirname(__file__), "artifacts")
os.makedirs(ARTIFACT_DIR, exist_ok=True)

MODEL_PATH = os.path.join(ARTIFACT_DIR, "model.pkl")
USER_MAP_PATH = os.path.join(ARTIFACT_DIR, "user_map.json")
ITEM_MAP_PATH = os.path.join(ARTIFACT_DIR, "item_map.json")
USER_ITEMS_PATH = os.path.join(ARTIFACT_DIR, "user_items.npz")  # optional CSR

def init_recommender() -> "Recommender":
    """Create recommender and load artifacts if available."""
    r = Recommender()
    r.load_artifacts()
    return r

class Recommender:
    """
    Core recommender class.

    Why: keeps state (model, maps, sparse matrix) loaded once at app startup.
    """

    def __init__(self):
        self.model: Optional[AlternatingLeastSquares] = None
        self.user_map: Dict[str, int] = {}
        self.item_map: Dict[str, int] = {}
        self.index_to_item: Dict[int, str] = {}
        self.user_items: Optional[sparse.csr_matrix] = None
        self.supabase = get_supabase_client()

    def load_artifacts(self):
        """Load saved model and maps from disk if available."""
        if os.path.exists(MODEL_PATH):
            self.model = joblib.load(MODEL_PATH)
        if os.path.exists(USER_MAP_PATH):
            with open(USER_MAP_PATH, "r") as f:
                self.user_map = json.load(f)
        if os.path.exists(ITEM_MAP_PATH):
            with open(ITEM_MAP_PATH, "r") as f:
                self.item_map = json.load(f)
            self.index_to_item = {v: k for k, v in self.item_map.items()}
        if os.path.exists(USER_ITEMS_PATH):
            loader = np.load(USER_ITEMS_PATH, allow_pickle=False)
            self.user_items = sparse.csr_matrix((loader["data"], loader["indices"], loader["indptr"]), shape=tuple(loader["shape"]))
        return True

    def save_artifacts(self):
        """Persist model, maps, and user_items (CSR) to disk."""
        if self.model is not None:
            joblib.dump(self.model, MODEL_PATH)
        with open(USER_MAP_PATH, "w") as f:
            json.dump(self.user_map, f)
        with open(ITEM_MAP_PATH, "w") as f:
            json.dump(self.item_map, f)
        if self.user_items is not None:
            # save CSR arrays
            np.savez_compressed(USER_ITEMS_PATH,
                                data=self.user_items.data,
                                indices=self.user_items.indices,
                                indptr=self.user_items.indptr,
                                shape=self.user_items.shape)
        return True

    def recommend_for_user(self, user_id: str, limit: int = 10) -> List[Dict[str, Any]]:
        """
        Return top `limit` recommended items for `user_id`.
        If user is unknown, return popular items as fallback.
        """
        # if maps or model missing, try fallback
        if not self.model or not self.item_map:
            return self._popular_items(limit)

        if user_id not in self.user_map:
            return self._popular_items(limit)

        user_index = self.user_map[user_id]

        # Prefer using the trained sparse matrix if available
        try:
            if self.user_items is not None:
                recs = self.model.recommend(userid=user_index, user_items=self.user_items, N=limit, filter_already_liked_items=False)
                item_indices = [int(item_idx) for item_idx, score in recs]
                scores = [float(score) for item_idx, score in recs]
            else:
                # fallback compute scores via dot product (less ideal)
                user_vec = self.model.user_factors[user_index]
                scores_all = self.model.item_factors.dot(user_vec)
                top_idx = np.argpartition(scores_all, -limit)[-limit:]
                top_sorted = top_idx[np.argsort(scores_all[top_idx])[::-1]]
                item_indices = [int(i) for i in top_sorted]
                scores = [float(scores_all[i]) for i in item_indices]
        except Exception:
            return self._popular_items(limit)

        # map back to item ids and fetch metadata
        item_ids = [self.index_to_item[idx] for idx in item_indices]
        items_meta = self._fetch_items_by_ids(item_ids)
        results = []
        for iid, score in zip(item_ids, scores):
            meta = items_meta.get(iid, {})
            results.append({"item_id": iid, "score": score, **meta})
        return results

    def retrain_from_supabase(self) -> Dict[str, Any]:
        """
        Fetch training data from Supabase, rebuild user-item matrix, train ALS, and save artifacts.
        Assumes tables `plans` and `interests` or a single `user_interest` event table — adjust queries to your schema.
        """
        # 1) Query Supabase for user-item interactions. Adjust these queries to your schema.
        # Expect a table with columns: user_id (str), item_id (str), weight (float)
        # If you have separate tables, join them in your DB or fetch and merge in python.
        resp = self.supabase.table("user_interest").select("*").execute()
        records = resp.data
        df = pd.DataFrame(records)
        if df.empty:
            raise RuntimeError("No training data found in `user_interest` table.")

        # 2) Build maps
        unique_users = df["user_id"].astype(str).unique().tolist()
        unique_items = df["item_id"].astype(str).unique().tolist()
        self.user_map = {uid: idx for idx, uid in enumerate(unique_users)}
        self.item_map = {iid: idx for idx, iid in enumerate(unique_items)}
        self.index_to_item = {v: k for k, v in self.item_map.items()}

        # 3) Build sparse matrix (rows=user_idx, cols=item_idx)
        rows = df["user_id"].astype(str).map(self.user_map).to_numpy()
        cols = df["item_id"].astype(str).map(self.item_map).to_numpy()
        if "weight" in df.columns:
            data = df["weight"].astype(float).to_numpy()
        elif "rating" in df.columns:
            data = df["rating"].astype(float).to_numpy()
        else:
            # implicit feedback: presence -> 1.0
            data = np.ones(len(df), dtype=float)

        user_items = sparse.csr_matrix((data, (rows, cols)), shape=(len(unique_users), len(unique_items)))
        self.user_items = user_items

        # 4) Train ALS
        als = AlternatingLeastSquares(factors=64, regularization=0.01, iterations=20, calculate_training_loss=False)
        # implicit expects item-user matrix
        item_user = (user_items.T).astype("double")
        als.fit(item_user)
        self.model = als

        # 5) Save artifacts
        self.save_artifacts()
        return {"users": len(unique_users), "items": len(unique_items)}

    def _fetch_items_by_ids(self, item_ids: List[str]) -> Dict[str, Dict[str, Any]]:
        """
        Fetch item metadata from Supabase `explore` table by item_id list.
        Returns map: item_id -> metadata dict.
        """
        if not item_ids:
            return {}
        # supabase client supports in queries via .in_
        resp = self.supabase.table("explore").select("*").in_("plan_id", item_ids).execute()
        rows = resp.data
        return {str(row["id"]): row for row in rows}

    def _popular_items(self, limit: int = 10) -> List[Dict[str, Any]]:
        """
        Fetch top popular items from Supabase (fallback).
        Assumes `explore` has `popularity` or `views` column; adjust accordingly.
        """
        try:
            resp = self.supabase.table("explore").select("*").order("popularity", desc=True).limit(limit).execute()
            rows = resp.data
            return [{"item_id": str(r["id"]), "score": None, **r} for r in rows]
        except Exception:
            return []
