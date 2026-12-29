WITH dataset AS (

    SELECT
        appointment_id,
        scheduled_at,
        appointment_date,
        prediction_at,
        prediction_eligibility_status,
        dataset_split,
        waiting_days,
        same_day_appointment

    FROM {{ ref('mart_ml_dataset_split') }}

)

SELECT *
FROM dataset

WHERE scheduled_at IS NULL

    OR appointment_date IS NULL

    OR prediction_at IS NULL

    OR TO_DATE(prediction_at) IS DISTINCT FROM
        DATEADD('day', -1, appointment_date)

    OR TO_TIME(prediction_at) IS DISTINCT FROM
        TIME '08:00:00'

    OR scheduled_at > prediction_at

    OR prediction_eligibility_status IS DISTINCT FROM
        'Eligible'

    OR dataset_split IS NULL

    OR dataset_split NOT IN (
        'Training',
        'Validation',
        'Testing'
    )

    OR waiting_days IS NULL

    OR waiting_days < 1

    OR waiting_days IS DISTINCT FROM
        DATEDIFF(
            'day',
            TO_DATE(scheduled_at),
            appointment_date
        )

    OR same_day_appointment IS DISTINCT FROM 0