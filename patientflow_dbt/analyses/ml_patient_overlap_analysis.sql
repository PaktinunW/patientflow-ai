WITH training_data AS (

    SELECT *
    FROM {{ ref('mart_ml_training_dataset') }}

),

split_assignment AS (

    SELECT
        patient_id,

        CASE
            WHEN appointment_date < '2016-05-25'
                THEN 'Training'

            WHEN appointment_date < '2016-06-02'
                THEN 'Validation'

            ELSE 'Testing'
        END AS dataset_split

    FROM training_data

),

patient_membership AS (

    SELECT
        patient_id,

        MAX(
            CASE WHEN dataset_split = 'Training'
                THEN 1 ELSE 0 END
        ) AS in_training,

        MAX(
            CASE WHEN dataset_split = 'Validation'
                THEN 1 ELSE 0 END
        ) AS in_validation,

        MAX(
            CASE WHEN dataset_split = 'Testing'
                THEN 1 ELSE 0 END
        ) AS in_testing

    FROM split_assignment

    GROUP BY patient_id

),

overlap_summary AS (

    SELECT
        COUNT(*) AS total_unique_patients,

        COUNT_IF(in_training = 1)
            AS training_patients,

        COUNT_IF(in_validation = 1)
            AS validation_patients,

        COUNT_IF(in_testing = 1)
            AS testing_patients,

        COUNT_IF(
            in_training = 1
            AND in_validation = 1
        ) AS training_validation_overlap,

        COUNT_IF(
            in_training = 1
            AND in_testing = 1
        ) AS training_testing_overlap,

        COUNT_IF(
            in_validation = 1
            AND in_testing = 1
        ) AS validation_testing_overlap,

        COUNT_IF(
            in_training = 1
            AND in_validation = 1
            AND in_testing = 1
        ) AS all_three_overlap,

        COUNT_IF(
            in_training = 0
            AND in_testing = 1
        ) AS testing_unseen_in_training

    FROM patient_membership

)

SELECT
    *,
    ROUND(
        100.0 * training_testing_overlap
        / NULLIF(testing_patients, 0),
        2
    ) AS testing_seen_in_training_pct,

    ROUND(
        100.0 * testing_unseen_in_training
        / NULLIF(testing_patients, 0),
        2
    ) AS testing_unseen_in_training_pct

FROM overlap_summary