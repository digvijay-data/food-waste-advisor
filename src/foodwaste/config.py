"""Static domain knowledge: menu catalogue, outlets, Indian festival calendar.

Shelf-life values are conservative hot/ambient holding times for cooked food,
in line with common food-safety guidance (cooked rice is the classic
*Bacillus cereus* risk and should not be held for long at room temperature).
Items marked ``carryover`` can be chilled and sold the next day; everything
else is discarded at close.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date


@dataclass(frozen=True)
class MenuItem:
    item_id: str
    name: str
    category: str
    is_veg: bool
    shelf_life_hrs: int
    unit_cost_inr: float  # food cost per portion
    price_inr: float  # menu price per portion
    portion_kg: float
    base_demand: float  # mean portions/day at an outlet of scale 1.0
    carryover: bool = False  # can be chilled and sold the next day
    hot_pref: bool = False  # sells more when it is cold or raining
    cold_pref: bool = False  # sells more when it is hot
    festive: bool = False  # sweets: spike around festivals


MENU: tuple[MenuItem, ...] = (
    MenuItem("RIC01", "Steamed Rice", "Rice & Biryani", True, 4, 15, 60, 0.20, 60),
    MenuItem("RIC02", "Veg Biryani", "Rice & Biryani", True, 6, 45, 160, 0.30, 35),
    MenuItem("RIC03", "Chicken Biryani", "Rice & Biryani", False, 6, 75, 240, 0.35, 45),
    MenuItem("RIC04", "Curd Rice", "Rice & Biryani", True, 4, 20, 80, 0.25, 20, cold_pref=True),
    MenuItem("CUR01", "Dal Tadka", "Curries", True, 8, 18, 110, 0.20, 50),
    MenuItem("CUR02", "Rajma Masala", "Curries", True, 8, 25, 130, 0.20, 25),
    MenuItem("CUR03", "Chole Masala", "Curries", True, 8, 22, 120, 0.20, 28),
    MenuItem("CUR04", "Paneer Butter Masala", "Curries", True, 8, 60, 220, 0.20, 35),
    MenuItem("CUR05", "Mixed Veg Curry", "Curries", True, 6, 25, 130, 0.20, 22),
    MenuItem("CUR06", "Butter Chicken", "Curries", False, 8, 85, 280, 0.22, 32),
    MenuItem("CUR07", "Fish Curry", "Curries", False, 6, 90, 260, 0.22, 14),
    MenuItem("BRD01", "Tawa Roti (2 pcs)", "Breads", True, 3, 6, 40, 0.08, 90),
    MenuItem("BRK01", "Idli Sambar", "Breakfast", True, 6, 15, 70, 0.25, 40),
    MenuItem("BRK02", "Masala Dosa", "Breakfast", True, 24, 20, 90, 0.25, 35, carryover=True),
    MenuItem("SNK01", "Samosa", "Snacks", True, 6, 8, 25, 0.08, 60, hot_pref=True),
    MenuItem("SNK02", "Veg Sandwich", "Snacks", True, 6, 18, 70, 0.15, 30),
    MenuItem("SNK03", "Tomato Soup", "Snacks", True, 8, 15, 90, 0.25, 18, hot_pref=True),
    MenuItem("DES01", "Gulab Jamun", "Desserts", True, 48, 12, 60, 0.10, 30, carryover=True, festive=True),
    MenuItem("DES02", "Rasmalai", "Desserts", True, 24, 25, 90, 0.12, 18, carryover=True, festive=True),
    MenuItem("DES03", "Fruit Salad", "Desserts", True, 4, 25, 90, 0.20, 16, cold_pref=True),
    MenuItem("BEV01", "Masala Chai", "Beverages", True, 2, 6, 25, 0.15, 120, hot_pref=True),
    MenuItem("BEV02", "Cold Coffee", "Beverages", True, 6, 20, 90, 0.25, 30, cold_pref=True),
    MenuItem("BEV03", "Fresh Lime Soda", "Beverages", True, 4, 8, 60, 0.30, 35, cold_pref=True),
)

MENU_BY_ID = {m.item_id: m for m in MENU}


@dataclass(frozen=True)
class Outlet:
    outlet_id: str
    name: str
    outlet_type: str
    city: str
    scale: float
    dow_factors: tuple[float, ...]  # Monday .. Sunday
    holiday_factor: float  # demand multiplier on public holidays
    rain_effect: float  # relative demand change on rainy days
    temp_base: float
    temp_amp: float
    monsoon_months: tuple[int, ...]
    excluded_items: tuple[str, ...] = ()


OUTLETS: tuple[Outlet, ...] = (
    Outlet(
        "OUT1", "Corporate Canteen", "Canteen", "Bengaluru", 1.0,
        (1.05, 1.10, 1.10, 1.05, 0.95, 0.25, 0.15), 0.20, -0.03,
        24.0, 3.5, (6, 7, 8, 9, 10), excluded_items=("CUR07", "DES02"),
    ),
    Outlet(
        "OUT2", "Family Restaurant", "Restaurant", "Pune", 0.9,
        (0.80, 0.75, 0.80, 0.85, 1.05, 1.45, 1.50), 1.30, -0.12,
        26.0, 5.0, (6, 7, 8, 9), excluded_items=("BRK01",),
    ),
    Outlet(
        "OUT3", "Cloud Kitchen", "Cloud Kitchen", "Gurugram", 0.8,
        (0.90, 0.90, 0.95, 0.95, 1.10, 1.25, 1.20), 1.15, 0.15,
        25.0, 9.0, (7, 8, 9), excluded_items=("BEV01", "BRK01", "SNK01"),
    ),
    Outlet(
        "OUT4", "Hospital Cafeteria", "Cafeteria", "Hyderabad", 0.7,
        (1.00, 1.00, 1.00, 1.00, 1.00, 0.90, 0.85), 0.85, -0.02,
        28.0, 5.0, (6, 7, 8, 9, 10), excluded_items=("CUR06", "BEV02"),
    ),
)

OUTLETS_BY_ID = {o.outlet_id: o for o in OUTLETS}

# National holidays and major festivals (2024-2026). Dates of lunar festivals
# follow the commonly published Indian calendar for that year.
PUBLIC_HOLIDAYS: dict[date, str] = {
    date(2024, 1, 26): "Republic Day",
    date(2024, 3, 25): "Holi",
    date(2024, 4, 11): "Eid al-Fitr",
    date(2024, 8, 15): "Independence Day",
    date(2024, 10, 2): "Gandhi Jayanti",
    date(2024, 10, 12): "Dussehra",
    date(2024, 11, 1): "Diwali",
    date(2024, 12, 25): "Christmas",
    date(2025, 1, 26): "Republic Day",
    date(2025, 3, 14): "Holi",
    date(2025, 3, 31): "Eid al-Fitr",
    date(2025, 8, 15): "Independence Day",
    date(2025, 10, 2): "Dussehra / Gandhi Jayanti",
    date(2025, 10, 20): "Diwali",
    date(2025, 12, 25): "Christmas",
    date(2026, 1, 26): "Republic Day",
    date(2026, 3, 4): "Holi",
    date(2026, 3, 20): "Eid al-Fitr",
    date(2026, 8, 15): "Independence Day",
    date(2026, 10, 2): "Gandhi Jayanti",
    date(2026, 10, 20): "Dussehra",
    date(2026, 11, 8): "Diwali",
    date(2026, 12, 25): "Christmas",
}

# Festivals that move sweets demand but are not office holidays.
FESTIVALS: dict[date, str] = {
    date(2024, 8, 19): "Raksha Bandhan",
    date(2024, 9, 7): "Ganesh Chaturthi",
    date(2025, 8, 9): "Raksha Bandhan",
    date(2025, 8, 27): "Ganesh Chaturthi",
    date(2026, 8, 28): "Raksha Bandhan",
    date(2026, 9, 14): "Ganesh Chaturthi",
}

# Navratri windows: many customers avoid non-veg food.
NAVRATRI: tuple[tuple[date, date], ...] = (
    (date(2024, 10, 3), date(2024, 10, 11)),
    (date(2025, 9, 22), date(2025, 10, 1)),
    (date(2026, 10, 11), date(2026, 10, 19)),
)

# Economic and environmental constants used by the advisor.
DISPOSAL_COST_INR_PER_KG = 4.0  # municipal / wet-waste hauling
CO2E_KG_PER_KG_FOOD_WASTE = 2.5  # order-of-magnitude lifecycle factor for cooked food
GOODWILL_SHARE_OF_PRICE = 0.10  # extra cost of a disappointed customer on a stock-out
CARRYOVER_OVERAGE_DISCOUNT = 0.30  # leftover of a carry-over item only loses ~30% of its cost
VARIABLE_PREP_OVERHEAD = 0.35  # LPG, labour time and packaging per portion, as a share of food cost
