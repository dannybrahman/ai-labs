# Sales discount policy

1. The standard maximum discount is **15%**.
2. Large orders, with a value of **10,000 USD or more**, may receive up to **20%**.
3. Order values in other currencies must be converted to USD using the official
   exchange rate (the `get_exchange_rate` tool) before applying rule 2.
4. Limits are inclusive: a discount exactly at the limit is allowed, and an order worth
   exactly 10,000 USD counts as a large order.
