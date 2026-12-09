SET XACT_ABORT ON;
BEGIN TRANSACTION;

IF OBJECT_ID(N'dbo.HawkeyeRuns', N'U') IS NULL
BEGIN
    CREATE TABLE dbo.HawkeyeRuns (
        id uniqueidentifier NOT NULL CONSTRAINT PK_HawkeyeRuns PRIMARY KEY,
        source_name nvarchar(100) NOT NULL,
        duration_seconds int NULL CHECK (duration_seconds BETWEEN 1 AND 86400),
        status varchar(16) NOT NULL,
        active_slot tinyint NULL,
        stop_requested bit NOT NULL DEFAULT 0,
        media_seconds decimal(12,3) NOT NULL DEFAULT 0,
        queued_segments int NOT NULL DEFAULT 0,
        created_at datetime2(3) NOT NULL DEFAULT SYSUTCDATETIME(),
        started_at datetime2(3) NULL,
        finished_at datetime2(3) NULL,
        message nvarchar(240) NULL,
        CONSTRAINT CK_HawkeyeRuns_status CHECK (
            (status IN ('queued','running','stopping') AND active_slot IS NOT NULL AND active_slot = 1)
            OR (status IN ('completed','stopped','failed','interrupted') AND active_slot IS NULL)
        )
    );

    CREATE UNIQUE INDEX UX_HawkeyeRuns_active
        ON dbo.HawkeyeRuns (active_slot) WHERE active_slot IS NOT NULL;
    CREATE INDEX IX_HawkeyeRuns_created ON dbo.HawkeyeRuns (created_at DESC);
END;

IF OBJECT_ID(N'dbo.HawkeyeLandings', N'U') IS NULL
BEGIN
    CREATE TABLE dbo.HawkeyeLandings (
        run_id uniqueidentifier NOT NULL CONSTRAINT FK_HawkeyeLandings_run REFERENCES dbo.HawkeyeRuns(id),
        sequence_no int NOT NULL CHECK (sequence_no > 0),
        contact_seconds decimal(12,3) NOT NULL CHECK (contact_seconds >= 0),
        score int NULL CHECK (score BETWEEN 0 AND 200),
        score_status nvarchar(16) NOT NULL CHECK (score_status IN (N'已计分', N'待复核', N'待确认')),
        CONSTRAINT PK_HawkeyeLandings PRIMARY KEY (run_id, sequence_no)
    );
END;

COMMIT TRANSACTION;
