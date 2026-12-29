WITH dataset AS (

    SELECT
        appointment_id,
        scheduled_at,
        appointment_date,
        prediction_at,
        prediction_eligibility_status

    FROM {{ ref('mart_ml_prediction_eligibility') }}

)

SELECT *
FROM dataset

WHERE prediction_eligibility_status IS NULL

    OR prediction_eligibility_status NOT IN (
        'Eligible',
        'Late Booking',
        'Invalid'
    )

    OR (
        prediction_eligibility_status = 'Eligible'
        AND (
            scheduled_at IS NULL
            OR appointment_date IS NULL
            OR prediction_at IS NULL
            OR scheduled_at > prediction_at
        )
    )

    OR (
        prediction_eligibility_status = 'Late Booking'
        AND (
            scheduled_at IS NULL
            OR appointment_date IS NULL
            OR prediction_at IS NULL
            OR scheduled_at <= prediction_at
        )
    )

    OR (
        prediction_eligibility_status = 'Invalid'
        AND scheduled_at IS NOT NULL
        AND appointment_date IS NOT NULL
    )