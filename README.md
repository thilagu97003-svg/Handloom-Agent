# Handloom Crafts: Full-Stack AI E-Commerce Platform

A full-stack e-commerce web application for authentic handloom products, built with **React (Vite)**, **Django REST Framework**, **PostgreSQL**, a **simulated checkout and payment flow**, and an **AI shopping agent that uses function calling** to search the catalog, compare products and manage the customer's cart.

**Live demo:** `https://handloom-agent.vercel.app`
**API:** `https://handloom-agent.onrender.com/api/`

---

## Key Features

### Storefront & Shopping Experience
* **Product catalog and discovery:** browse by category, active offers, seasonal banners and featured collections.
* **Cart and checkout:** cart management, coupon validation with minimum-order rules, shipping charge and free-shipping threshold.
* **Payments:** end-to-end checkout in **mock payment mode** (modular, ready for Razorpay keys).
* **Order management and tracking:** order status (`Placed`, `Packed`, `Shipped`, `Out for delivery`, `Delivered`), courier and tracking ID, cancellation and refund status.

### AI Shopping Agent (function calling)
* An LLM agent (`core/agent.py`, `core/agent_tools.py`) that decides **which tool to call**, runs it on the live database, reads the result and answers. It can handle multi-step shopping conversations (see the sample below).
* Also answers store questions: coupons, offers, shipping, refund policy and the logged-in customer's order status.
* Replies in the language the customer uses (English, Tanglish or Tamil).

### Authentication & Security
* **JWT authentication** (login, registration, refresh and blacklist) using `djangorestframework-simplejwt`.
* **OTP and email notifications** over SMTP, with API rate limiting.

### Admin Control
* **Django admin** for products, categories, banners, offers, coupons, orders, refunds and site settings.

---

## AI Agent: How It Works

```text
Customer message
      |
      v
Rule gate (obvious off-topic messages never reach the LLM)
      |
      v
Agent loop (max 5 steps)  <------------------------+
  LLM + tool definitions                           |
      |                                            |
      |-- tool call? --> run tool on the DB -------+  (result goes back to the LLM)
      |
      v
Final answer + product cards + cart_updated flag
      |
      v
React chat widget  (refreshes the cart icon when the cart changed)
```

### Tools

| Tool | What it does | Needs login |
| :--- | :--- | :---: |
| `search_products` | Search by keywords, category, fabric, price range, stock | No |
| `get_product_details` | Price, stock, fabric, weave, GSM, colour, care instructions | No |
| `compare_products` | Side-by-side comparison of 2 to 4 products | No |
| `add_to_cart` | Adds a product to the customer's cart (stock checked) | Yes |
| `view_cart` | Shows cart items and subtotal | Yes |

### Safety and reliability

* **Identity comes from the JWT**, never from tool arguments, so the agent can only touch the logged-in customer's own cart.
* `add_to_cart` runs only when the customer clearly asks; stock limits and a per-item quantity cap are enforced in the tool, not in the prompt.
* Product names are resolved server-side (slug, exact name or best unambiguous match); if several products match, the agent asks which one.
* **Store-only scope:** off-topic questions get a fixed refusal text, so general answers cannot leak through.
* The agent never promises a refund or return; it explains the policy and sends the customer to the Contact page.
* **Fallbacks:** if the LLM is unreachable or rejects the request, the older JSON answerer and then a rule-based answerer take over, so the chat never breaks.
* Rate limit: 20 requests per minute per IP on `/api/agent/chat/`.

### Sample conversation

| Customer | Agent behaviour |
| :--- | :--- |
| "Show silk sarees" | Calls `search_products`, lists the silk sarees in stock with prices and shows product cards |
| "Compare Soft Silk Saree and Kanchipuram Silk Saree" | Calls `compare_products`, compares price, GSM, weave, stock and says which is cheaper |
| "Add the cheaper one to cart" | Calls `add_to_cart` for the cheaper saree, confirms it and the cart subtotal; the cart icon count updates |
| "What is in my cart?" | Calls `view_cart` and lists the items with the subtotal |
| (not logged in) "Put the first one in my cart" | `add_to_cart` returns `login_required`; the agent asks the customer to log in first |

The chat response also returns `tools_used` and `cart_updated`; the widget shows which tools ran under each reply.

---

## Tech Stack

* **Frontend:** React, Vite, Tailwind CSS, JavaScript
* **Backend:** Python, Django 6.1, Django REST Framework, SimpleJWT
* **AI:** any OpenAI-compatible chat API with tool calling (developed with Groq `openai/gpt-oss-120b`)
* **Database:** PostgreSQL (production) / SQLite (local development)
* **Payments and services:** mock payment gateway (Razorpay-ready), SMTP email, WhiteNoise
* **Deployment:** Vercel (frontend) and Render (backend + PostgreSQL)

---

## Project Structure

```text
handloom-store/
├── backend/
│   ├── accounts/          # Custom user model, JWT auth, OTP and profile
│   ├── config/            # Settings, root URLs, WSGI/ASGI
│   ├── core/              # AI agent (agent.py, agent_tools.py, agent_views.py), banners, offers, site settings, contact
│   ├── orders/            # Cart, checkout, payment verification, tracking and refunds
│   ├── store/             # Product catalog and categories
│   ├── seed_images/       # Sample product and banner images
│   ├── manage.py
│   └── requirements.txt
│
├── frontend/
│   ├── public/
│   ├── src/               # Components (incl. ChatWidget), pages, context and API client
│   ├── index.html
│   ├── package.json
│   └── vite.config.js
│
├── .gitignore
└── README.md
```

---

## Local Setup & Installation

### 1. Clone the repository
```bash
git clone https://github.com/thilagu97003-svg/handloom-store.git
cd handloom-store
```

### 2. Backend (Django)
```bash
cd backend
python -m venv venv
venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

Create a `.env` file inside `backend/`:
```env
SECRET_KEY=your_django_secret_key
DEBUG=True
PAYMENT_PROVIDER=mock
EMAIL_HOST_USER=your_email@gmail.com
EMAIL_APP_PASSWORD=your_app_password

# AI agent (any OpenAI-compatible endpoint with tool calling)
LLM_API_KEY=your_llm_api_key
LLM_BASE_URL=https://api.groq.com/openai/v1
LLM_MODEL=openai/gpt-oss-120b
```

Without `LLM_API_KEY` the chat still works in a basic rule-based mode.

Run migrations, seed the store data and start the server:
```bash
python manage.py migrate
python manage.py seed_store
python manage.py runserver
```

### 3. Frontend (React + Vite)
```bash
cd frontend
npm install
npm run dev
```
The frontend runs at `http://localhost:5173` and talks to the API at `http://127.0.0.1:8000`. To use a different backend URL, create `frontend/.env.local`:
```env
VITE_API_URL=http://127.0.0.1:8001
```

---

## Deployment

| Part | Platform | Notes |
| :--- | :--- | :--- |
| Frontend | Vercel | Set `VITE_API_URL` to the Render backend URL |
| Backend | Render | Set `SECRET_KEY`, `DEBUG=False`, `FRONTEND_URL` (the Vercel URL), `LLM_API_KEY`, `LLM_BASE_URL`, `LLM_MODEL` and the database URL |
| Database | PostgreSQL (Render or Neon) | Needed in production; SQLite data is lost on redeploy |

---

## API Overview

| Endpoint | Module | Description |
| :--- | :--- | :--- |
| `/api/auth/` | `accounts` | Registration, JWT login, token refresh, OTP verification |
| `/api/` | `store` | Products, categories, search and filters |
| `/api/` | `orders` | Cart, coupons, checkout, mock payment, order history, refunds |
| `/api/` | `core` | Banners, site settings, contact form |
| `/api/agent/chat/` | `core` | AI shopping agent (POST `message`, optional `history`; guests and logged-in users) |
| `/admin/` | Django admin | Store administration |

### Agent endpoint

```http
POST /api/agent/chat/
Authorization: Bearer <access token>   (optional; needed for cart tools)
Content-Type: application/json

{ "message": "Show silk sarees", "history": [ { "role": "user", "content": "..." } ] }
```

Response:
```json
{
  "answer": "...",
  "on_topic": true,
  "products": [ { "name": "...", "slug": "...", "final_price": 4499, "image": "..." } ],
  "mode": "agent",
  "cart_updated": false,
  "tools_used": ["search_products"]
}
