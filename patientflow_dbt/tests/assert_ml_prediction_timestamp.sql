WITH dataset AS (

    SELECT
        appointment_id,
        appointment_date,
        prediction_at

    FROM {{ ref('mart_ml_prediction_eligibility') }}

)

SELECT *
FROM dataset

WHERE appointment_date IS NULL

    OR prediction_at IS NULL

    OR TO_DATE(prediction_at) IS DISTINCT FROM
        DATEADD('day', -1, appointment_date)

    OR TO_TIME(prediction_at) IS DISTINCT FROM
        TIME '08:00:00'