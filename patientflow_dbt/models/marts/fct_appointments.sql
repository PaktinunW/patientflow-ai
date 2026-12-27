WITH appointment_features AS (

    SELECT *
    FROM {{ ref('int_appointment_features') }}

)

SELECT *
FROM appointment_features