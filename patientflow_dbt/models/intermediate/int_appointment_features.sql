
WITH appointments AS (

    SELECT *
    FROM {{ ref('stg_appointments') }}

),

features AS (

    SELECT
        *,

        DATEDIFF(
            'day',
            TO_DATE(scheduled_at),
            appointment_date
        ) AS waiting_days,

        CASE
            WHEN age < 18 THEN '0-17'
            WHEN age < 35 THEN '18-34'
            WHEN age < 50 THEN '35-49'
            WHEN age < 65 THEN '50-64'
            ELSE '65+'
        END AS age_group,

        DAYNAME(appointment_date)
            AS appointment_weekday,

        MONTH(appointment_date)
            AS appointment_month,

        HOUR(scheduled_at)
            AS scheduled_hour,

        CASE
            WHEN TO_DATE(scheduled_at) = appointment_date
            THEN 1
            ELSE 0
        END AS same_day_appointment,

        hypertension + diabetes
            AS chronic_condition_count,

        CASE
            WHEN hypertension = 1
              OR diabetes = 1
            THEN 1
            WHEN hypertension = 0
             AND diabetes = 0
            THEN 0
            ELSE NULL
        END AS has_chronic_condition

    FROM appointments

)

SELECT *
FROM features
