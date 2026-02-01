from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from faker import Faker


# =========================
# Config
# =========================
@dataclass
class Config:
    seed: int = 42
    start_date: str = "2022-01-01"
    end_date: str = "2024-12-31"

    n_customers: int = 5000
    avg_accounts_per_customer: float = 1.5  # target mean
    loan_rate: float = 0.60                 # fraction of customers who ever take a loan

    # credit dynamics
    base_default_rate: float = 0.12         # overall ballpark (not exact)
    currency: str = "NGN"

    # volumes
    avg_txn_per_account_month: int = 18     # target transaction intensity


# =========================
# Helpers
# =========================
def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def date_range_month_starts(start: str, end: str) -> pd.DatetimeIndex:
    return pd.date_range(start=start, end=end, freq="MS")


def clamp(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return np.minimum(np.maximum(x, lo), hi)


def weighted_choice(rng: np.random.Generator, items, probs, size: int):
    return rng.choice(items, size=size, replace=True, p=np.array(probs) / np.sum(probs))


# =========================
# Generation logic
# =========================
def generate_customers(cfg: Config, rng: np.random.Generator) -> pd.DataFrame:
    fake = Faker()
    Faker.seed(cfg.seed)

    customer_ids = [f"CUST_{i:06d}" for i in range(1, cfg.n_customers + 1)]

    # Nigeria-ish regions (simple)
    regions = ["Lagos", "Abuja", "Rivers", "Oyo", "Kaduna", "Kano", "Edo", "Delta", "Enugu", "Ogun"]
    region = weighted_choice(rng, regions, probs=[0.22, 0.08, 0.07, 0.08, 0.08, 0.08, 0.09, 0.08, 0.10, 0.12], size=cfg.n_customers)

    employment = ["employed", "self_employed", "student", "unemployed"]
    employment_status = weighted_choice(rng, employment, probs=[0.58, 0.24, 0.08, 0.10], size=cfg.n_customers)

    # Ages 19–60
    age = rng.integers(19, 61, size=cfg.n_customers)

    # Customer since between start_date-18mo and end_date-6mo
    start = pd.Timestamp(cfg.start_date) - pd.DateOffset(months=18)
    end = pd.Timestamp(cfg.end_date) - pd.DateOffset(months=6)
    customer_since = start + pd.to_timedelta(rng.integers(0, (end - start).days + 1, size=cfg.n_customers), unit="D")
    customer_since = pd.to_datetime(customer_since).normalize()

    # Income by employment bucket (rough NGN monthly)
    # Use lognormal so it’s realistic-ish (heavy tail)
    income = np.zeros(cfg.n_customers, dtype=float)
    for i, emp in enumerate(employment_status):
        if emp == "employed":
            income[i] = rng.lognormal(mean=np.log(220000), sigma=0.55)
        elif emp == "self_employed":
            income[i] = rng.lognormal(mean=np.log(180000), sigma=0.75)
        elif emp == "student":
            income[i] = rng.lognormal(mean=np.log(65000), sigma=0.60)
        else:  # unemployed
            income[i] = rng.lognormal(mean=np.log(45000), sigma=0.65)

    income = np.round(clamp(income, 25000, 2500000), 2)

    # Phone/email as non-sensitive placeholders (synthetic)
    phone = [fake.msisdn()[:11] for _ in range(cfg.n_customers)]
    email = [f"{fake.user_name()}@example.com" for _ in range(cfg.n_customers)]

    customers = pd.DataFrame({
        "customer_id": customer_ids,
        "age": age,
        "employment_status": employment_status,
        "income_monthly": income,
        "region": region,
        "customer_since": customer_since.astype("datetime64[ns]"),
        "phone": phone,
        "email": email,
    })
    return customers


def generate_accounts(cfg: Config, rng: np.random.Generator, customers: pd.DataFrame) -> pd.DataFrame:
    # Decide number of accounts per customer: mostly 1, some 2, few 3
    probs = [0.70, 0.25, 0.05]
    n_per = rng.choice([1, 2, 3], size=len(customers), p=probs)

    account_rows = []
    acc_id = 1

    acc_types = ["current", "savings", "wallet"]
    acc_type_probs = [0.60, 0.20, 0.20]

    for cust_id, since, k in zip(customers["customer_id"], customers["customer_since"], n_per):
        for _ in range(int(k)):
            account_id = f"ACC_{acc_id:07d}"
            acc_id += 1

            opened_date = since + pd.to_timedelta(int(rng.integers(0, 120)), unit="D")
            opened_date = pd.to_datetime(opened_date).normalize()

            account_type = rng.choice(acc_types, p=acc_type_probs)

            # credit limit only for "current" (simplified)
            income = float(customers.loc[customers["customer_id"] == cust_id, "income_monthly"].iloc[0])
            if account_type == "current":
                credit_limit = float(np.round(clamp(rng.normal(loc=0.8 * income, scale=0.4 * income), 30000, 3000000), 2))
            else:
                credit_limit = 0.0

            current_balance = float(np.round(clamp(rng.normal(loc=0.12 * income, scale=0.35 * income), -200000, 5000000), 2))

            status = rng.choice(["active", "closed"], p=[0.94, 0.06])

            account_rows.append({
                "account_id": account_id,
                "customer_id": cust_id,
                "account_type": account_type,
                "opened_date": opened_date,
                "current_balance": current_balance,
                "credit_limit": credit_limit,
                "status": status,
            })

    accounts = pd.DataFrame(account_rows)
    return accounts


def generate_loans(cfg: Config, rng: np.random.Generator, customers: pd.DataFrame) -> pd.DataFrame:
    eligible = customers["customer_id"].to_numpy()
    n_borrowers = int(np.round(cfg.loan_rate * len(customers)))
    borrowers = rng.choice(eligible, size=n_borrowers, replace=False)

    loan_rows = []
    loan_id = 1

    terms = np.array([3, 6, 9, 12])
    term_probs = np.array([0.18, 0.42, 0.20, 0.20])

    for cust_id in borrowers:
        # Some customers take multiple loans over 3 years
        n_loans = rng.choice([1, 2, 3], p=[0.70, 0.22, 0.08])
        income = float(customers.loc[customers["customer_id"] == cust_id, "income_monthly"].iloc[0])
        cust_since = pd.to_datetime(customers.loc[customers["customer_id"] == cust_id, "customer_since"].iloc[0])

        for _ in range(int(n_loans)):
            loan_start_min = max(pd.Timestamp(cfg.start_date), cust_since + pd.DateOffset(months=1))
            loan_start_max = pd.Timestamp(cfg.end_date) - pd.DateOffset(months=2)
            if loan_start_min >= loan_start_max:
                continue

            start_dt = loan_start_min + pd.to_timedelta(int(rng.integers(0, (loan_start_max - loan_start_min).days + 1)), unit="D")
            start_dt = pd.to_datetime(start_dt).normalize()

            term = int(rng.choice(terms, p=term_probs))

            # Loan amount relative to income; clamp to reasonable
            amount = rng.lognormal(mean=np.log(max(income * 1.2, 50000)), sigma=0.7)
            amount = float(np.round(clamp(np.array([amount]), 20000, 8000000)[0], 2))

            # Simple interest rate band
            interest_rate = float(np.round(clamp(rng.normal(0.08, 0.03), 0.03, 0.25), 4))

            loan_rows.append({
                "loan_id": f"LN_{loan_id:07d}",
                "customer_id": cust_id,
                "loan_amount": amount,
                "interest_rate": interest_rate,
                "loan_term_months": term,
                "loan_start_date": start_dt,
                "loan_status": "active",  # will be updated later
            })
            loan_id += 1

    loans = pd.DataFrame(loan_rows).sort_values("loan_start_date").reset_index(drop=True)

    # Mark some loans "closed" if end date before end_date
    loans["loan_end_date"] = loans["loan_start_date"] + pd.to_timedelta(loans["loan_term_months"] * 30, unit="D")
    loans.loc[loans["loan_end_date"] < pd.Timestamp(cfg.end_date), "loan_status"] = "closed"
    return loans


def generate_payments(cfg: Config, rng: np.random.Generator, loans: pd.DataFrame, customers: pd.DataFrame) -> pd.DataFrame:
    """
    Generates monthly scheduled payments for each loan, with late/missed behavior.
    Also creates a loan-level default label later.
    """
    payments = []

    # risk factors: higher DTI-ish = more late/missed
    income_map = customers.set_index("customer_id")["income_monthly"]

    for i, row in loans.iterrows():
        loan_id = row["loan_id"]
        cust_id = row["customer_id"]
        amount = float(row["loan_amount"])
        term = int(row["loan_term_months"])
        start_dt = pd.to_datetime(row["loan_start_date"])

        income = float(income_map.loc[cust_id])
        # DTI proxy
        dti = amount / max(income, 1.0)

        # base probabilities
        base_late = 0.08
        base_miss = 0.03

        # increase with DTI
        late_p = float(clamp(np.array([base_late + 0.03 * np.log1p(dti)]), 0.03, 0.35)[0])
        miss_p = float(clamp(np.array([base_miss + 0.02 * np.log1p(dti)]), 0.01, 0.25)[0])

        # monthly due on start day (clipped to 28)
        due_day = int(min(max(start_dt.day, 1), 28))

        # simple fixed instalment (interest ignored for v1 label clarity)
        amount_due = np.round(amount / term, 2)

        defaulted = False
        missed_streak = 0

        for m in range(term):
            due_date = (start_dt + pd.DateOffset(months=m)).replace(day=due_day)
            if due_date > pd.Timestamp(cfg.end_date):
                break

            u = rng.random()
            if u < miss_p:
                status = "missed"
                payment_date = pd.NaT
                amount_paid = 0.0
                days_late = 0
                missed_streak += 1
            elif u < (miss_p + late_p):
                status = "late"
                days_late = int(rng.integers(3, 25))
                payment_date = due_date + pd.to_timedelta(days_late, unit="D")
                # partial sometimes
                if rng.random() < 0.15:
                    amount_paid = float(np.round(amount_due * rng.uniform(0.4, 0.9), 2))
                else:
                    amount_paid = float(amount_due)
                missed_streak = 0
            else:
                status = "on_time"
                payment_date = due_date
                amount_paid = float(amount_due)
                days_late = 0
                missed_streak = 0

            # Simple default definition (v1):
            # default if 3 missed in a row OR missed + very late pattern accumulates
            if missed_streak >= 3:
                defaulted = True

            payments.append({
                "payment_id": f"PMT_{loan_id}_{m+1:02d}",
                "loan_id": loan_id,
                "customer_id": cust_id,
                "due_date": due_date,
                "payment_date": payment_date,
                "amount_due": float(amount_due),
                "amount_paid": float(amount_paid),
                "payment_status": status,
                "days_late": int(days_late),
            })

            if defaulted:
                # stop scheduling after default (like charge-off)
                break

    payments_df = pd.DataFrame(payments)
    return payments_df


def apply_default_labels(loans: pd.DataFrame, payments: pd.DataFrame) -> pd.DataFrame:
    """
    Create loan-level default label based on payments pattern.
    """
    # default if ever had 3 consecutive missed OR any missed beyond 90 days late equivalent
    # (we encoded 3 missed as stop condition already)
    # Here, we infer default if loan has >=3 missed payments OR ends early with many misses
    p = payments.copy()
    p["missed"] = (p["payment_status"] == "missed").astype(int)

    missed_counts = p.groupby("loan_id")["missed"].sum().rename("missed_count")
    loan_len = p.groupby("loan_id").size().rename("n_scheduled_payments")

    loan_level = pd.concat([missed_counts, loan_len], axis=1).reset_index()
    loan_level["defaulted"] = (loan_level["missed_count"] >= 3).astype(int)

    loans2 = loans.merge(loan_level[["loan_id", "defaulted", "missed_count", "n_scheduled_payments"]], on="loan_id", how="left")
    loans2[["defaulted", "missed_count", "n_scheduled_payments"]] = loans2[["defaulted", "missed_count", "n_scheduled_payments"]].fillna(0).astype(int)
    return loans2


def generate_transactions(cfg: Config, rng: np.random.Generator, accounts: pd.DataFrame, customers: pd.DataFrame) -> pd.DataFrame:
    """
    Generate transactions for each account across the historical window.
    """
    months = date_range_month_starts(cfg.start_date, cfg.end_date)
    cust_income = customers.set_index("customer_id")["income_monthly"]

    rows = []
    txn_counter = 1

    categories_debit = np.array(["food", "transport", "airtime_data", "rent", "utilities", "shopping", "health", "fees"])
    categories_credit = np.array(["salary", "transfer_in", "refund", "cash_in"])

    for _, acc in accounts.iterrows():
        acc_id = acc["account_id"]
        cust_id = acc["customer_id"]
        income = float(cust_income.loc[cust_id])

        # each account has its own activity multiplier
        mult = rng.uniform(0.6, 1.4)

        for ms in months:
            # Poisson volume per month
            lam = cfg.avg_txn_per_account_month * mult
            n = int(rng.poisson(lam))
            if n <= 0:
                continue

            # pick random days in month
            month_start = ms
            month_end = (ms + pd.offsets.MonthEnd(1)).normalize()
            n_days = (month_end - month_start).days + 1
            day_offsets = rng.integers(0, n_days, size=n)
            dates = (month_start + pd.to_timedelta(day_offsets, unit="D")).astype("datetime64[ns]")

            # mostly debits
            is_credit = rng.random(n) < 0.18
            direction = np.where(is_credit, "credit", "debit")
            category = np.where(
                is_credit,
                rng.choice(categories_credit, size=n),
                rng.choice(categories_debit, size=n),
            )

            # amounts
            credit_amt = rng.lognormal(mean=np.log(max(income / 6, 20000)), sigma=0.6, size=n)
            debit_amt = rng.lognormal(mean=np.log(max(income / 10, 8000)), sigma=0.7, size=n)
            amount = np.where(is_credit, credit_amt, debit_amt)
            amount = np.round(clamp(amount, 200, 8000000), 2)

            for j in range(n):
                rows.append({
                    "transaction_id": f"TXN_{txn_counter:010d}",
                    "account_id": acc_id,
                    "customer_id": cust_id,
                    "transaction_date": dates[j],
                    "amount": float(amount[j]),
                    "direction": str(direction[j]),
                    "merchant_category": str(category[j]),
                })
                txn_counter += 1

    tx = pd.DataFrame(rows)
    return tx


def main():
    cfg = Config()
    rng = set_seed(cfg.seed)

    out_dir = Path("data/synthetic/history")
    ensure_dir(out_dir)

    print("Generating customers...")
    customers = generate_customers(cfg, rng)

    print("Generating accounts...")
    accounts = generate_accounts(cfg, rng, customers)

    print("Generating loans...")
    loans = generate_loans(cfg, rng, customers)

    print("Generating payments...")
    payments = generate_payments(cfg, rng, loans, customers)

    print("Labelling defaults on loans...")
    loans_labeled = apply_default_labels(loans, payments)

    print("Generating transactions (can take a bit)...")
    transactions = generate_transactions(cfg, rng, accounts, customers)

    # Save
    customers.to_csv(out_dir / "customers.csv", index=False)
    accounts.to_csv(out_dir / "accounts.csv", index=False)
    loans_labeled.drop(columns=["loan_end_date"], errors="ignore").to_csv(out_dir / "loans.csv", index=False)
    payments.to_csv(out_dir / "payments.csv", index=False)
    transactions.to_csv(out_dir / "transactions.csv", index=False)

    meta = {
        "generated_at_utc": datetime.utcnow().isoformat(timespec="seconds"),
        "config": cfg.__dict__,
        "counts": {
            "customers": int(len(customers)),
            "accounts": int(len(accounts)),
            "loans": int(len(loans_labeled)),
            "payments": int(len(payments)),
            "transactions": int(len(transactions)),
        },
    }
    (out_dir / "meta.json").write_text(pd.Series(meta).to_json(indent=2))

    print("✅ Done. Files written to data/synthetic/history/")
    for k, v in meta["counts"].items():
        print(f" - {k}: {v:,}")


if __name__ == "__main__":
    main()
