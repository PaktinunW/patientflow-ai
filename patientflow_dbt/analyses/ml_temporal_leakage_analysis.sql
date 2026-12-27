WITH training_data AS (

    SELECT *
    FROM {{ ref('mart_ml_training_dataset') }}

),

split_assignment AS (

    SELECT
        appointment_id,
        patient_id,
        scheduled_at,
        appointment_date,
        waiting_days,
        no_show_flag,

        CASE
            WHEN appointment_date < '2016-05-25'
                THEN 'Training'

            WHEN appointment_date < '2016-06-02'
                THEN 'Validation'

            ELSE 'Testing'
        END AS dataset_split,

        CASE
            WHEN appointment_date < '2016-05-25'
                THEN NULL

            WHEN appointment_date < '2016-06-02'
                THEN TO_DATE('2016-05-25')

            ELSE TO_DATE('2016-06-02')
        END AS split_start_date

    FROM training_data

),

leakage_assessment AS (

    SELECT
        *,

        CASE
            WHEN split_start_date IS NOT NULL
                AND TO_DATE(scheduled_at) < split_start_date
                THEN 1
            ELSE 0
        END AS booked_before_split_start

    FROM split_assignment

)

SELECT
    dataset_split,

    COUNT(*) AS total_records,

    SUM(booked_before_split_start)
        AS cross_boundary_records,

    COUNT(*) - SUM(booked_before_split_start)
        AS within_boundary_records,

    ROUND(
        100.0 * SUM(booked_before_split_start)
        / NULLIF(COUNT(*), 0),
        2
    ) AS cross_boundary_pct,

    SUM(
        CASE
            WHEN booked_before_split_start = 1
                THEN no_show_flag
            ELSE 0
        END
    ) AS cross_boundary_no_shows,

    ROUND(
        AVG(
            CASE
                WHEN booked_before_split_start = 1
                    THEN waiting_days
            END
        ),
        2
    ) AS avg_cross_boundary_waiting_days

FROM leakage_assessment

GROUP BY dataset_split

ORDER BY CASE dataset_split
    WHEN 'Training' THEN 1
    WHEN 'Validation' THEN 2
    WHEN 'Testing' THEN 3
END