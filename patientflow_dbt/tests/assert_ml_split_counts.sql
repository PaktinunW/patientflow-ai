WITH expected_counts AS (

    SELECT
        COUNT(*) AS total_records,

        COALESCE(
            COUNT_IF(dataset_split = 'Training'), 0
        ) AS training_records,

        COALESCE(
            COUNT_IF(dataset_split = 'Validation'), 0
        ) AS validation_records,

        COALESCE(
            COUNT_IF(dataset_split = 'Testing'), 0
        ) AS testing_records

    FROM {{ ref('mart_ml_prediction_eligibility') }}

    WHERE prediction_eligibility_status = 'Eligible'

        AND dataset_split IN (
            'Training',
            'Validation',
            'Testing'
        )

),

actual_counts AS (

    SELECT
        COUNT(*) AS total_records,

        COALESCE(
            COUNT_IF(dataset_split = 'Training'), 0
        ) AS training_records,

        COALESCE(
            COUNT_IF(dataset_split = 'Validation'), 0
        ) AS validation_records,

        COALESCE(
            COUNT_IF(dataset_split = 'Testing'), 0
        ) AS testing_records,

        COALESCE(
            COUNT_IF(
                dataset_split IS NULL
                OR dataset_split NOT IN (
                    'Training',
                    'Validation',
                    'Testing'
                )
            ), 0
        ) AS invalid_split_records

    FROM {{ ref('mart_ml_dataset_split') }}

)

SELECT
    e.total_records AS expected_total_records,
    a.total_records AS actual_total_records,

    e.training_records AS expected_training_records,
    a.training_records AS actual_training_records,

    e.validation_records AS expected_validation_records,
    a.validation_records AS actual_validation_records,

    e.testing_records AS expected_testing_records,
    a.testing_records AS actual_testing_records,

    a.invalid_split_records

FROM expected_counts AS e

CROSS JOIN actual_counts AS a

WHERE e.total_records <> a.total_records

    OR e.training_records <> a.training_records

    OR e.validation_records <> a.validation_records

    OR e.testing_records <> a.testing_records

    OR a.invalid_split_records <> 0

    OR a.training_records = 0

    OR a.validation_records = 0

    OR a.testing_records = 0