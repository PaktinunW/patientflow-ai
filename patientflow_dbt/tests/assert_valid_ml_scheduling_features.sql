SELECT
    appointment_id,
    scheduled_at,
    appointment_date,
    waiting_days,
    appointment_month,
    scheduled_hour,
    same_day_appointment

FROM {{ ref('mart_ml_training_dataset') }}

WHERE waiting_days < 0

    OR waiting_days != DATEDIFF(
        'day',
        TO_DATE(scheduled_at),
        appointment_date
    )

    OR appointment_month NOT BETWEEN 1 AND 12

    OR appointment_month != MONTH(appointment_date)

    OR scheduled_hour NOT BETWEEN 0 AND 23

    OR scheduled_hour != HOUR(scheduled_at)

    OR same_day_appointment != CASE
        WHEN waiting_days = 0 THEN 1
        ELSE 0
    END