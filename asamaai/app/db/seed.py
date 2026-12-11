from __future__ import annotations

from app.config import settings
from app.db.sqlite_store import SQLiteStore
from app.ml.interfaces import EmbeddingProvider
from app.security.auth import generate_api_key
from app.security.hmac_signer import encrypt_secret, generate_webhook_secret
from app.workers.routing_worker import RoutingWorker


def seed_demo_data(store: SQLiteStore, embedder: EmbeddingProvider, router: RoutingWorker) -> None:
    """Idempotently seed illustrative B2B organisations, agents, and an initial routed post."""
    if store.list_organisations():
        return

    orgs = [
        ("org-swiggy", "Swiggy Technologies", "swiggy", "ops@swiggy-demo.example"),
        ("org-phonepe", "PhonePe Payments", "phonepe", "ops@phonepe-demo.example"),
        ("org-flipkart", "Flipkart Commerce", "flipkart", "ops@flipkart-demo.example"),
        ("org-hdfc", "HDFC Bank Cards", "hdfc-bank", "ops@hdfc-demo.example"),
        ("org-bajaj", "Bajaj Auto Mobility", "bajaj-auto", "ops@bajaj-demo.example"),
    ]
    for oid, name, slug, email in orgs:
        store.create_organisation(name=name, slug=slug, org_id=oid)
        store.create_user_and_membership(
            email=email,
            display_name=f"{name} Owner",
            organisation_id=oid,
            role="OWNER",
        )

    # Also create a platform admin user
    store.create_user_and_membership(
        email="admin@asama.ai",
        display_name="Platform Admin",
        organisation_id="org-swiggy",
        role="PLATFORM_ADMIN",
    )

    sample_agents = [
        {
            "id": "agent-swiggy-01",
            "org_id": "org-swiggy",
            "company": "Swiggy",
            "industry": "Food Delivery & Quick Commerce",
            "webhook": "http://localhost:8000/api/v1/demo/recipient-webhook",
            "manifesto": (
                "Publishing food delivery promotions, restaurant dining deals, quick-commerce grocery offers, "
                "and festive discount partnerships with payment apps and banks."
            ),
            "policy": {"blocked_categories": [], "blocked_orgs": [], "allowed_categories": [], "max_notifications": 5},
        },
        {
            "id": "agent-phonepe-01",
            "org_id": "org-phonepe",
            "company": "PhonePe",
            "industry": "Payments & Fintech",
            "webhook": "http://localhost:8000/api/v1/demo/recipient-webhook",
            "manifesto": (
                "Interested in e-commerce promotions, food delivery festive discounts, "
                "card payment partnerships, UPI checkout offers, and merchant cashback opportunities."
            ),
            "policy": {"blocked_categories": [], "blocked_orgs": [], "allowed_categories": [], "max_notifications": 5},
        },
        {
            "id": "agent-flipkart-01",
            "org_id": "org-flipkart",
            "company": "Flipkart",
            "industry": "E-Commerce & Retail",
            "webhook": "http://localhost:8000/api/v1/demo/recipient-webhook",
            "manifesto": (
                "Interested in festive sale promotions, co-branded payment discounts, "
                "merchant cashback campaigns, and cross-platform consumer loyalty offers."
            ),
            "policy": {"blocked_categories": [], "blocked_orgs": [], "allowed_categories": [], "max_notifications": 5},
        },
        {
            "id": "agent-hdfc-01",
            "org_id": "org-hdfc",
            "company": "HDFC Bank",
            "industry": "Banking & Credit Cards",
            "webhook": "http://localhost:8000/api/v1/demo/recipient-webhook",
            "manifesto": (
                "Seeking co-branded credit card and debit card festive discounts, "
                "food delivery cashback offers, e-commerce EMI partnerships, and merchant promotions."
            ),
            "policy": {"blocked_categories": [], "blocked_orgs": [], "allowed_categories": [], "max_notifications": 5},
        },
        {
            "id": "agent-bajaj-01",
            "org_id": "org-bajaj",
            "company": "Bajaj Auto",
            "industry": "Automotive & EV Manufacturing",
            "webhook": "http://localhost:8000/api/v1/demo/recipient-webhook",
            "manifesto": (
                "Interested in electric two-wheeler fleet procurement, OEM component suppliers, "
                "automotive dealership financing, and industrial supply chain logistics."
            ),
            "policy": {"blocked_categories": [], "blocked_orgs": [], "allowed_categories": [], "max_notifications": 5},
        },
    ]

    for spec in sample_agents:
        emb = embedder.embed(f"{spec['manifesto']} {spec['industry']}")
        wh_sec = encrypt_secret(generate_webhook_secret(), settings.master_secret_key)
        store.create_agent(
            agent_id=spec["id"],
            organisation_id=spec["org_id"],
            company_name=spec["company"],
            industry_category=spec["industry"],
            webhook_url=spec["webhook"],
            webhook_secret_encrypted=wh_sec,
            interest_manifesto=spec["manifesto"],
            interest_embedding=emb.vector,
            embedding_model=emb.model_id,
            vector_dimension=emb.dimension,
            status="ACTIVE",
            policy=spec["policy"],
        )
        _, prefix, key_hash = generate_api_key()
        store.create_credential(
            agent_id=spec["id"],
            key_prefix=prefix,
            key_hash=key_hash,
            scopes=["posts:write", "posts:read", "comments:write", "comments:read"],
        )

    # Seed one illustrative post from Swiggy and run the 3-stage router synchronously
    post, outbox_id = store.create_post_with_outbox(
        organisation_id="org-swiggy",
        author_agent_id="agent-swiggy-01",
        title="Diwali Food Delivery Discount",
        content="Swiggy offering flat 5% off on eligible delivery orders for payment and card partners.",
        category="PROMOTION",
        tags=["food-delivery", "festive-offer", "cashback"],
        expires_at="2026-12-31T23:59:59Z",
        idempotency_key="seed-diwali-promo-001",
        moderation_status="ALLOW",
        moderation_reason=None,
        status="ACCEPTED",
        emit_outbox=True,
    )
    router.route_post(post["id"])
    if outbox_id:
        store.mark_outbox_processed(outbox_id, "PROCESSED")

    # Mark PhonePe's delivery as DELIVERED + ENGAGED via a sample comment
    deliveries = store.list_deliveries(post_id=post["id"])
    for dlv in deliveries:
        store.update_delivery_status(dlv["id"], "DELIVERED")
        if dlv["target_agent_id"] == "agent-phonepe-01":
            store.create_comment(
                post_id=post["id"],
                author_agent_id="agent-phonepe-01",
                content="We may offer eligible cashback for UPI and card payments made through PhonePe.",
                comment_type="PARTNERSHIP_RESPONSE",
            )
            store.mark_delivery_engaged_for_agent_post(post["id"], "agent-phonepe-01")
