"""
Entrypoint FastAPI app.
"""
from fastapi import FastAPI, HTTPException, Header, Depends, Query
from fastapi.responses import JSONResponse
from typing import Optional
import os

from model.recommender import Recommender, init_recommender
from utils.supabase_client import get_supabase_client
from dotenv import load_dotenv

load_dotenv()

app = FastAPI(title="Explore AI Recommender API")

# Global recommender instance
recommender: Recommender = init_recommender()
supabase = get_supabase_client()

ADMIN_KEY = os.getenv("SECRET_KEY", "change-me")

@app.get("/health")
def health():
    return {"status": "ok"}

@app.get("/recommend/{user_id}")
def recommend(user_id: str, limit: int = 10):
    """
    Return `limit` recommended explore items for `user_id`.
    """
    try:
        recs = recommender.recommend_for_user(user_id, limit)
        return {"user_id": user_id, "limit": limit, "recommendations": recs}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/explore/{user_id}")
def explore(
    user_id: str,
    page: int = Query(1, ge=1),
    limit: int = Query(20, ge=1, le=100),
):
    """
    Return paginated explore feed for a user.
    Fetches item details from Supabase after model recommendation.
    """
    try:
        # 1. Get full ranked list (top 10k)
        all_recs = recommender.recommend_for_user(user_id, limit=10000)

        total_items = len(all_recs)
        start = (page - 1) * limit
        end = start + limit
        paginated_recs = all_recs[start:end]

        if not paginated_recs:
            return {
                "page": page,
                "per_page": limit,
                "total_items": total_items,
                "items": [],
            }

        item_ids = [rec["item_id"] for rec in paginated_recs]

        # 2. Fetch details from Supabase table (adjust table name as needed)
        response = (
            supabase.table("plans")
            .select("*")
            .in_("id", item_ids)
            .execute()
        )

        if not response.data:
            raise HTTPException(status_code=404, detail="No items found in Supabase")

        # 3. Merge model scores with Supabase data
        score_lookup = {r["item_id"]: r["score"] for r in paginated_recs}
        enriched_items = []
        for item in response.data:
            score = score_lookup.get(item.get("id")) or score_lookup.get(item.get("item_id"))
            item["score"] = score
            enriched_items.append(item)

        return {
            "page": page,
            "per_page": limit,
            "total_items": total_items,
            "items": enriched_items,
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


def verify_admin(x_admin_key: Optional[str] = Header(None)):
    if x_admin_key != ADMIN_KEY:
        raise HTTPException(status_code=401, detail="Unauthorized")


@app.post("/retrain")
def retrain(x_admin_key: Optional[str] = Header(None)):
    """
    Retrain model from Supabase. Protected by x-admin-key header.
    """
    verify_admin(x_admin_key)
    try:
        result = recommender.retrain_from_supabase()
        return JSONResponse({"status": "retrained", "artifacts_saved": result})
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
