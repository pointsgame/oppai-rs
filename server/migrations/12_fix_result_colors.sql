-- Resignations and grounding wins were saved with the winner's color, while
-- the color means the player who lost, as with timeouts.
UPDATE games
SET "result" = CASE "result"
  WHEN 'resignedred' THEN 'resignedblack'::gameresult
  WHEN 'resignedblack' THEN 'resignedred'::gameresult
  WHEN 'groundedred' THEN 'groundedblack'::gameresult
  WHEN 'groundedblack' THEN 'groundedred'::gameresult
END
WHERE "result" IN ('resignedred', 'resignedblack', 'groundedred', 'groundedblack');
