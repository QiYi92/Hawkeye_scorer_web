SET XACT_ABORT ON;

IF COL_LENGTH(N'dbo.HawkeyeRuns', N'deleted_at') IS NULL
    ALTER TABLE dbo.HawkeyeRuns ADD deleted_at datetime2(3) NULL;
