SET XACT_ABORT ON;

IF COL_LENGTH(N'dbo.HawkeyeRuns', N'pending_scoring_segments') IS NULL
    ALTER TABLE dbo.HawkeyeRuns ADD pending_scoring_segments int NULL
        CHECK (pending_scoring_segments >= 0);

IF COL_LENGTH(N'dbo.HawkeyeRuns', N'completed_scoring_segments') IS NULL
    ALTER TABLE dbo.HawkeyeRuns ADD completed_scoring_segments int NULL
        CHECK (completed_scoring_segments >= 0);
