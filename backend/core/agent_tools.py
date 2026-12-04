"""Function-calling tools for the shopping agent.

The LLM never touches the database directly. It can only call these tools, and every tool
works on data the server already loaded (or on the logged-in user's own cart). The customer
identity always comes from the JWT on the request, never from tool arguments.
"""
import re

MAX_QTY = 10

# ----------------------------------------------------------------------------------
# tool schemas (OpenAI / Groq function-calling format)
# ----------------------------------------------------------------------------------
TOOLS = [
    {"type": "function", "function": {
        "name": "search_products",
        "description": "Search the store catalog. Use this whenever the customer wants to find, browse or filter "
                       "products (by type, fabric, colour, category or price). Returns up to 5 products.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "Keywords, e.g. 'silk saree' or 'cotton veshti'. Empty to just filter."},
            "category": {"type": "string", "description": "Category name, e.g. 'Sarees', 'Men's Wear'. Optional."},
            "fabric": {"type": "string", "description": "Fabric, e.g. 'Silk' or 'Cotton'. Optional."},
            "min_price": {"type": "number", "description": "Minimum price in rupees. Optional."},
            "max_price": {"type": "number", "description": "Maximum price in rupees. Optional."},
            "in_stock_only": {"type": "boolean", "description": "Only products that are in stock."},
        }, "required": []}}},
    {"type": "function", "function": {
        "name": "get_product_details",
        "description": "Get full details of ONE product: price, stock, fabric, weave, GSM, colour, care, description.",
        "parameters": {"type": "object", "properties": {
            "product": {"type": "string", "description": "Product slug or product name."},
        }, "required": ["product"]}}},
    {"type": "function", "function": {
        "name": "compare_products",
        "description": "Compare 2 to 4 products side by side (price, fabric, weave, GSM, colour, stock).",
        "parameters": {"type": "object", "properties": {
            "products": {"type": "array", "items": {"type": "string"}, "description": "2 to 4 product slugs or names."},
        }, "required": ["products"]}}},
    {"type": "function", "function": {
        "name": "add_to_cart",
        "description": "Add a product to the logged-in customer's cart. Call it ONLY when the customer clearly asks "
                       "to add or put a specific product in the cart.",
        "parameters": {"type": "object", "properties": {
            "product": {"type": "string", "description": "Product slug or product name."},
            "quantity": {"type": "integer", "description": "How many to add (default 1)."},
        }, "required": ["product"]}}},
    {"type": "function", "function": {
        "name": "view_cart",
        "description": "Show what is currently in the logged-in customer's cart with the subtotal.",
        "parameters": {"type": "object", "properties": {}, "required": []}}},
]


# ----------------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------------
def _slim(p):
    return {"name": p["name"], "slug": p["slug"], "category": p["category"], "price": p["price"],
            "final_price": p["final_price"], "on_offer": bool(p["discount_price"]), "stock": p["stock"],
            "fabric": p["fabric"], "weave": p["weave"], "color": p["color"]}


def _num(x):
    try:
        return float(x) if x not in (None, "") else None
    except (TypeError, ValueError):
        return None


def _norm(x):
    """lowercase, unify dash styles and quotes, drop punctuation noise, collapse spaces"""
    x = str(x or "").lower()
    for ch in ("\u2013", "\u2014", "\u2212"):
        x = x.replace(ch, "-")
    x = x.replace("\u2019", "'").replace("\u201c", "").replace("\u201d", "").replace('"', "")
    x = re.sub(r"\s*-\s*", " - ", x)
    return re.sub(r"\s+", " ", x).strip()


def resolve(ctx, ref):
    """Find ONE product from a slug or a (possibly partial) name. Returns (product, candidates)."""
    from .agent import score, tokens
    ref = str(ref or "").strip()
    if not ref:
        return None, []
    low, prods = _norm(ref), ctx["products"]
    for p in prods:
        if p["slug"].lower() == ref.lower():
            return p, []
    exact = [p for p in prods if _norm(p["name"]) == low]
    if len(exact) == 1:
        return exact[0], []
    part = [p for p in prods if low in _norm(p["name"])]
    if len(part) == 1:
        return part[0], []
    toks = tokens(ref)
    scored = sorted(((score(p, toks), p) for p in (part or prods)), key=lambda x: -x[0]) if toks else []
    scored = [(s, p) for s, p in scored if s > 0]
    if len(scored) == 1 or (len(scored) > 1 and scored[0][0] > scored[1][0]):
        return scored[0][1], []          # one clearly best match
    return None, [p for _, p in scored[:3]]


def _not_found(ref, cands):
    if cands:
        return {"error": "Several products could match. Ask the customer which one.",
                "candidates": [c["name"] for c in cands]}
    return {"error": f"No product found for '{ref}'."}


def _cart_summary(user):
    from orders.models import Cart
    cart = Cart.objects.filter(user=user).first()
    items, subtotal = [], 0.0
    if cart:
        for it in cart.items.select_related("product"):
            line = float(it.product.final_price) * it.quantity
            subtotal += line
            items.append({"name": it.product.name, "quantity": it.quantity,
                          "unit_price": float(it.product.final_price), "line_total": line})
    return {"items": items, "item_count": sum(i["quantity"] for i in items), "subtotal": subtotal}


# ----------------------------------------------------------------------------------
# tools
# ----------------------------------------------------------------------------------
def search_products(ctx, query="", category="", fabric="", min_price=None, max_price=None, in_stock_only=False):
    from .agent import norm_token, score, tokens
    cand = ctx["products"]
    if category:
        ct = [norm_token(w) for w in re.findall(r"[a-z]+", str(category).lower()) if len(w) >= 3]
        cand = [p for p in cand if all(t in p["category"].lower() for t in ct)]
    if fabric:
        cand = [p for p in cand if str(fabric).lower() in p["fabric"].lower()]
    lo, hi = _num(min_price), _num(max_price)
    if lo is not None:
        cand = [p for p in cand if p["final_price"] >= lo]
    if hi is not None:
        cand = [p for p in cand if p["final_price"] <= hi]
    if in_stock_only:
        cand = [p for p in cand if p["stock"] > 0]
    toks = tokens(str(query or ""))
    if toks:
        scored = sorted(((score(p, toks), p) for p in cand), key=lambda x: (-x[0], x[1]["final_price"]))
        cand = [p for s, p in scored if s > 0]
    else:
        cand = sorted(cand, key=lambda p: p["final_price"])
    top = cand[:5]
    ctx["cards"] = top
    return {"count": len(top), "products": [_slim(p) for p in top]} if top \
        else {"count": 0, "products": [], "note": "No matching products."}


def get_product_details(ctx, product):
    p, cands = resolve(ctx, product)
    if not p:
        return _not_found(product, cands)
    ctx["cards"] = [p]
    out = _slim(p)
    out.update({"mrp": p["price"], "gsm": p["gsm"], "care": p["care"], "description": p["description"][:400],
                "availability": "out of stock" if p["stock"] == 0 else f"{p['stock']} in stock"})
    return out


def compare_products(ctx, products):
    if not isinstance(products, list) or not 2 <= len(products) <= 4:
        return {"error": "Give 2 to 4 products to compare."}
    found = []
    for ref in products:
        p, cands = resolve(ctx, ref)
        if not p:
            return _not_found(ref, cands)
        if p not in found:
            found.append(p)
    if len(found) < 2:
        return {"error": "Need 2 different products to compare."}
    ctx["cards"] = found
    return {"comparison": [dict(_slim(p), gsm=p["gsm"], care=p["care"]) for p in found],
            "cheapest": min(found, key=lambda p: p["final_price"])["name"]}


def add_to_cart(ctx, product, quantity=1):
    user = ctx["user"]
    if not user:
        return {"error": "login_required", "message": "The customer is not logged in. Ask them to login first, then try again."}
    p, cands = resolve(ctx, product)
    if not p:
        return _not_found(product, cands)
    try:
        qty = max(1, min(int(quantity or 1), MAX_QTY))
    except (TypeError, ValueError):
        qty = 1

    from django.db import transaction
    from orders.models import Cart, CartItem
    from store.models import Product
    obj = Product.objects.filter(slug=p["slug"], is_active=True).first()
    if not obj or obj.stock <= 0:
        return {"error": f"{p['name']} is out of stock."}
    with transaction.atomic():
        cart, _ = Cart.objects.get_or_create(user=user)
        item = CartItem.objects.filter(cart=cart, product=obj).first()
        new_qty = (item.quantity if item else 0) + qty
        if new_qty > obj.stock:
            return {"error": f"Only {obj.stock} of {obj.name} available (already in cart: {item.quantity if item else 0})."}
        if item:
            item.quantity = new_qty
            item.save(update_fields=["quantity"])
        else:
            CartItem.objects.create(cart=cart, product=obj, quantity=qty)
    ctx["cards"] = [p]
    ctx["cart_updated"] = True
    return {"added": p["name"], "quantity_added": qty, "cart": _cart_summary(user)}


def view_cart(ctx):
    if not ctx["user"]:
        return {"error": "login_required", "message": "The customer is not logged in. Ask them to login to see their cart."}
    return _cart_summary(ctx["user"])


REGISTRY = {"search_products": search_products, "get_product_details": get_product_details,
            "compare_products": compare_products, "add_to_cart": add_to_cart, "view_cart": view_cart}


def run_tool(name, args, ctx):
    fn = REGISTRY.get(name)
    if not fn:
        return {"error": f"Unknown tool '{name}'."}
    try:
        return fn(ctx, **args)
    except TypeError:
        return {"error": "Invalid arguments for this tool."}
    except Exception as e:  # never let a tool crash the chat
        return {"error": f"Tool failed: {e.__class__.__name__}"}