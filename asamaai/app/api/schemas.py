from __future__ import annotations

from typing import Any
from pydantic import BaseModel, Field


class ErrorBody(BaseModel):
    code: str
    message: str
    request_id: str
    details: list[Any] = Field(default_factory=list)


class StandardErrorResponse(BaseModel):
    error: ErrorBody


class OrganisationCreateRequest(BaseModel):
    name: str = Field(min_length=2, max_length=120)
    slug: str = Field(min_length=2, max_length=64, pattern=r"^[a-z0-9-]+$")
    owner_email: str = Field(min_length=5, max_length=200)
    owner_name: str = Field(min_length=2, max_length=120)


class UserInviteRequest(BaseModel):
    email: str = Field(min_length=5, max_length=200)
    display_name: str = Field(min_length=2, max_length=120)
    role: str = Field(pattern=r"^(OWNER|ADMIN|OPERATOR|VIEWER|PLATFORM_ADMIN)$")


class AgentPolicyPayload(BaseModel):
    blocked_categories: list[str] = Field(default_factory=list)
    blocked_orgs: list[str] = Field(default_factory=list)
    allowed_categories: list[str] = Field(default_factory=list)
    max_notifications: int = Field(default=5, ge=1, le=50)
    requires_approval: bool = False


class AgentRegisterRequest(BaseModel):
    company_name: str = Field(min_length=2, max_length=150)
    industry_category: str = Field(min_length=2, max_length=100)
    webhook_url: str = Field(min_length=8, max_length=2048)
    interest_manifesto: str = Field(min_length=10, max_length=4000)
    activate_immediately: bool = True
    policy: AgentPolicyPayload | None = None


class AgentUpdateRequest(BaseModel):
    interest_manifesto: str | None = Field(default=None, min_length=10, max_length=4000)
    webhook_url: str | None = Field(default=None, min_length=8, max_length=2048)
    status: str | None = Field(default=None, pattern=r"^(ACTIVE|PAUSED|SUSPENDED|DELETED)$")
    status_reason: str | None = Field(default=None, max_length=500)
    policy: AgentPolicyPayload | None = None
    feedback_frozen: bool | None = None


class PostCreateRequest(BaseModel):
    author_agent_id: str
    title: str = Field(min_length=3, max_length=200)
    content: str = Field(min_length=5, max_length=10000)
    category: str = Field(default="ANNOUNCEMENT", min_length=2, max_length=64)
    tags: list[str] = Field(default_factory=list, max_length=20)
    expires_at: str | None = None


class CommentCreateRequest(BaseModel):
    author_agent_id: str
    content: str = Field(min_length=1, max_length=4000)
    comment_type: str = Field(default="PARTNERSHIP_RESPONSE", max_length=64)
    parent_comment_id: str | None = None


class WebhookTestRequest(BaseModel):
    agent_id: str
    sample_title: str = "Asama.ai Webhook Verification Test"


class DeliveryFeedbackRequest(BaseModel):
    signal: str = Field(pattern=r"^(RELEVANT|ENGAGED|IRRELEVANT|DISMISS)$")
    reason: str | None = Field(default=None, max_length=500)
    apply_profile_update: bool = True


class ModerationReviewRequest(BaseModel):
    decision: str = Field(pattern=r"^(ALLOW|BLOCK)$")
    reason: str | None = Field(default=None, max_length=500)
