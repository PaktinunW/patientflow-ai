WITH dataset AS (

    SELECT
        appointment_id,
        appointment_date,
        dataset_split

    FROM {{ ref('mart_ml_dataset_split') }}

)

SELECT *
FROM dataset

WHERE appointment_date IS NULL

    OR dataset_split IS NULL

    OR dataset_split NOT IN (
        'Training',
        'Validation',
        'Testing'
    )

    OR (
        dataset_split = 'Training'
        AND appointment_date >= DATE '2016-05-24'
    )

    OR (
        dataset_split = 'Validation'
        AND (
            appointment_date < DATE '2016-05-25'
            OR appointment_date >= DATE '2016-06-01'
        )
    )

    OR (
        dataset_split = 'Testing'
        AND appointment_date < DATE '2016-06-02'
    )

    OR appointment_date IN (
        DATE '2016-05-24',
        DATE '2016-06-01'
    )