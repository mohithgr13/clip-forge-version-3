"""ClipForge AI - Users, Plans & Credit Management API Routes"""
from starlette.concurrency import run_in_threadpool
from fastapi import APIRouter, Depends, HTTPException
from app.schemas.schemas import UserProfile, PlanUpgradeRequest
from app.api.auth import get_current_user
from app.core.gemini_usage import gemini_usage
from app.core.plans import PLANS, get_plan_limits
from app.core.database import (
    upsert_user,
    record_credit_transaction,
    get_credit_transactions,
    count_user_monthly_uploads,
)

router = APIRouter()


@router.get("/plans")
async def get_plans():
    """Get available subscription plans."""
    return PLANS


@router.get("/profile", response_model=UserProfile)
async def get_profile(user: dict = Depends(get_current_user)):
    """Get user profile."""
    return UserProfile(**user)


@router.get("/credits")
async def get_credits(user: dict = Depends(get_current_user)):
    """Get current credit balance, monthly usage vs plan limits, and ledger history."""
    plan_name = user.get("plan", "free")
    limits = get_plan_limits(plan_name)
    uploads_used = count_user_monthly_uploads(user["id"])
    return {
        "credits": int(user.get("credits", 0)),
        "credits_remaining": int(user.get("credits", 0)),
        "plan": plan_name,
        "limits": limits,
        "monthly_uploads_used": uploads_used,
        "monthly_uploads_limit": limits["uploads_per_month"],
        "transactions": get_credit_transactions(user["id"], limit=25),
    }


@router.get("/gemini-usage")
async def get_gemini_usage(user: dict = Depends(get_current_user)):
    return await run_in_threadpool(gemini_usage)


@router.post("/upgrade")
async def upgrade_plan(
    data: PlanUpgradeRequest,
    user: dict = Depends(get_current_user),
):
    """Switch/upgrade user subscription plan and allocate plan credits (local billing)."""
    target_plan = data.plan.strip().lower()
    if target_plan not in PLANS:
        raise HTTPException(status_code=400, detail=f"Unsupported plan: {data.plan}")

    current_plan = user.get("plan", "free").lower()
    if target_plan == current_plan:
        return {
            "message": f"You are already on the {PLANS[target_plan].name} plan.",
            "user": UserProfile(**user),
        }

    limits = PLANS[target_plan].limits
    credit_grant = 0
    if target_plan in ("pro", "business"):
        credit_grant = int(limits.get("monthly_credits", 0))
        user["credits"] = int(user.get("credits", 0)) + credit_grant
        record_credit_transaction(
            user["id"],
            +credit_grant,
            user["credits"],
            f"Plan upgrade to {PLANS[target_plan].name} ({data.billing_cycle})",
        )

    user["plan"] = target_plan
    upsert_user(user)

    return {
        "message": (
            f"Switched to {PLANS[target_plan].name} plan"
            + (f" (+{credit_grant} credits added)" if credit_grant else "")
        ),
        "user": UserProfile(**user),
    }
