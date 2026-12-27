WITH training_data AS (

    SELECT *
    FROM {{ ref('mart_ml_training_dataset') }}

),

split_assignment AS (

    SELECT
        *,

        CASE

            WHEN appointment_date < '2016-05-25'
                THEN 'Training'

            WHEN TO_DATE(scheduled_at) >= '2016-05-25'
                AND appointment_date < '2016-06-02'
                THEN 'Validation'

            WHEN TO_DATE(scheduled_at) >= '2016-06-02'
                THEN 'Testing'

            ELSE 'Excluded'

        END AS dataset_split

    FROM training_data

)

SELECT
    dataset_split,

    COUNT(*) AS total_records,

    COUNT(DISTINCT patient_id)
        AS total_patients,

    SUM(no_show_flag)
        AS total_no_shows,

    ROUND(
        100.0 * SUM(no_show_flag)
        / NULLIF(COUNT(*), 0),
        2
    ) AS no_show_rate_pct,

    ROUND(
        100.0 * COUNT(*)
        / SUM(COUNT(*)) OVER (),
        2
    ) AS dataset_pct

FROM split_assignment

GROUP BY dataset_split

ORDER BY CASE dataset_split
    WHEN 'Training' THEN 1
    WHEN 'Validation' THEN 2
    WHEN 'Testing' THEN 3
    ELSE 4
END