SELECT
    COUNT(*) AS scenario_count

FROM {{ ref('mart_business_impact') }}

HAVING COUNT(*) <> 3