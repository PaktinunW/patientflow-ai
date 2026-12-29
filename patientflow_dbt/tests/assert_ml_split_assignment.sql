WITH dataset AS (

    SELECT
        appointment_id,
        appointment_date,
        prediction_eligibility_status,
        dataset_split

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

    OR dataset_split IS NULL

    OR dataset_split NOT IN (
        'Training',
        'Validation',
        'Testing',
        'Boundary Gap',
        'Late Booking',
        'Invalid'
    )

    OR (
        prediction_eligibility_status = 'Invalid'
        AND dataset_split <> 'Invalid'
    )

    OR (
        prediction_eligibility_status = 'Late Booking'
        AND dataset_split <> 'Late Booking'
    )

    OR (
        prediction_eligibility_status = 'Eligible'
        AND (
            appointment_date IS NULL
            OR dataset_split NOT IN (
                'Training',
                'Validation',
                'Testing',
                'Boundary Gap'
            )
        )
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

    OR (
        dataset_split = 'Boundary Gap'
        AND appointment_date NOT IN (
            DATE '2016-05-24',
            DATE '2016-06-01'
        )
    )