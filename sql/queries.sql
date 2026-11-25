-- Q1 Revenue by Plan

SELECT
    p.plan_name,
    SUM(r.amount_inr) AS total_revenue,
    ROUND(AVG(r.amount_inr), 2) AS avg_recharge,
    COUNT(DISTINCT r.subscriber_id) AS unique_subscribers
FROM recharges r
INNER JOIN subscribers s
    ON r.subscriber_id = s.subscriber_id
INNER JOIN plans p
    ON s.plan_id = p.plan_id
WHERE r.status = 'success'
GROUP BY p.plan_name
ORDER BY total_revenue DESC

-- Q2 Subscribers who never successfully recharged

SELECT 
    s.*
FROM subscribers s
LEFT JOIN recharges r
    ON s.subscriber_id = r.subscriber_id
    AND r.status = 'success'
WHERE r.recharge_id IS NULL;

-- Q3 Ranking within city

WITH subscriber_totals AS (
    SELECT
        s.city,
        s.subscriber_id,
        SUM(r.amount_inr) AS total_recharge
    FROM subscribers s
    INNER JOIN recharges r
        ON s.subscriber_id = r.subscriber_id
    WHERE r.status = 'success'
    GROUP BY
        s.city,
        s.subscriber_id
)

SELECT
    city,
    subscriber_id,
    total_recharge,

    RANK() OVER (
        PARTITION BY city
        ORDER BY total_recharge DESC
    ) AS rank_value,

    DENSE_RANK() OVER (
        PARTITION BY city
        ORDER BY total_recharge DESC
    ) AS dense_rank_value,

    ROW_NUMBER() OVER (
        PARTITION BY city
        ORDER BY total_recharge DESC,
                 subscriber_id
    ) AS row_number_value

FROM subscriber_totals;

-- Q4 Running Total

SELECT
    recharge_id,
    recharge_date,
    amount_inr,
    SUM(amount_inr) OVER (
        ORDER BY recharge_date,
                 recharge_id
    ) AS running_total
FROM recharges
WHERE subscriber_id = 'TP00010'
    AND status = 'success'
ORDER BY recharge_date,
         recharge_id;