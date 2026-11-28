# Frontend Wire Contract (Planned Paid-Publishing Endpoints)

When paid-publishing endpoints are added to this backend, the web client expects these field and route names (exact business rules are up to product specification):

1. **Articles (`/api/articles`, `/api/articles/feed`, `/api/articles/{slug}`):**
   - Optional request fields on `article` (`POST` / `PUT`): `paidOnly` (`bool`, default `false`), `publishAt` (`str | None`, ISO-8601 datetime), `coAuthorUsername` (`str | None`), `coAuthorSplitPercent` (`int | None`, `0..100`)
   - Response fields on `article` (when applicable): `paidOnly` (`bool`), `locked` (`bool`), `publishAt` (`str | None`), `coAuthorUsername` (`str | None`), `coAuthorSplitPercent` (`int | None`)
2. **Writer Pricing & Coupons:**
   - `PUT /api/user` accepts `subscriptionPriceCents` (`int | None`) inside `user` (and `User` response includes `subscriptionPriceCents`)
   - `POST /api/user/coupons` accepts `{"coupon": {"code": str, "percentOff": int | None, "amountOffCents": int | None}}`
3. **Reader Subscriptions, Cancellations & Refunds:**
   - `POST /api/profiles/{username}/subscribe` accepts optional `{"couponCode": str | None}` and returns `{"subscription": {"writer": str, "status": str, "firstMonthPriceCents": int, "recurringPriceCents": int}}`
   - `DELETE /api/profiles/{username}/subscribe` cancels the current user's subscription to `{username}`
   - `POST /api/profiles/{username}/subscribers/{subscriber_username}/refund` (called by `{username}`) refunds `{subscriber_username}`'s subscription
4. **Writer Monthly Payout Summary:**
   - `GET /api/user/payouts?month=YYYY-MM` (optional `month` query param defaulting to current UTC `YYYY-MM`) returns `{"payout": {"month": str, "grossCents": int, "refundsCents": int, "platformFeeCents": int, "netPayoutCents": int}}`
