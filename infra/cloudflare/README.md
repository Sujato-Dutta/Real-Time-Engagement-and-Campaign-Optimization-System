# Cloudflare Pages Deployment Guide

The frontend is built using standard Vanilla HTML, CSS, and Modern JavaScript with zero build steps or complex framework dependencies.

## Deployment Steps

1. Log into your **Cloudflare Dashboard** and navigate to **Workers & Pages**.
2. Select **Create application** > **Pages** > **Connect to Git**.
3. Select your repository.
4. Configure Build settings:
   - **Framework preset**: `None`
   - **Build command**: Leave empty (no build step needed)
   - **Build output directory**: `frontend`
5. Click **Save and Deploy**.
6. Set the environment variable or configure `ENGAGEMENT_API_BASE` directly in the UI Settings to point to your live Render backend URL.
